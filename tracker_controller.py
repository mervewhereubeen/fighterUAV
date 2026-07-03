#!/usr/bin/env python3

import asyncio
import logging
import math
import time
import threading
import numpy as np
import cv2
from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from mavsdk import System
from mavsdk.offboard import OffboardError, VelocityNedYaw, PositionNedYaw, VelocityBodyYawspeed, Attitude

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("TrackerController")


class TrackerVisionNode(Node):
    def __init__(self):
        super().__init__('tracker_vision_node')
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(
            Image,
            '/tracker/camera/image_raw',
            self.image_callback,
            10
        )
        self.lock = threading.Lock()
        self.dx = 0.0
        self.dy = 0.0
        self.target_area = 0.0
        self.last_update_time = 0.0

        # --- YENİ: filtrelenmiş (gürültüsü azaltılmış) hata değerleri ---
        # Ham kontur tespiti karesel gürültülü olduğundan, yaw/vz komutlarını
        # doğrudan ham dx/dy üzerinden değil, üstel hareketli ortalama (EMA)
        # üzerinden hesaplıyoruz. Bu, VISUAL_TRACK/LOCKED sırasında titreşimi
        # ciddi oranda azaltır.
        self.filtered_dx = 0.0
        self.filtered_dy = 0.0
        self.ema_alpha = 0.35  # 0-1 arası; büyüdükçe daha az filtreleme

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"CvBridge error: {e}")
            return

        h, w, _ = cv_image.shape
        cx, cy = w // 2, h // 2

        # Convert to HSV for robust color segmentation in Gazebo
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # Cessna has dark gray fuselage and blue wings/elevons.
        lower_blue = np.array([90, 40, 40])
        upper_blue = np.array([130, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        lower_gray = np.array([0, 0, 30])
        upper_gray = np.array([180, 60, 150])
        mask_gray = cv2.inRange(hsv, lower_gray, upper_gray)

        mask = cv2.bitwise_or(mask_blue, mask_gray)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        with self.lock:
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)

                if area > 120:
                    M = cv2.moments(largest_contour)
                    if M["m00"] > 0:
                        tx = int(M["m10"] / M["m00"])
                        ty = int(M["m01"] / M["m00"])

                        raw_dx = (tx - cx) / cx
                        raw_dy = (ty - cy) / cy

                        # EMA filtresi uygula
                        self.filtered_dx = (self.ema_alpha * raw_dx) + (1 - self.ema_alpha) * self.filtered_dx
                        self.filtered_dy = (self.ema_alpha * raw_dy) + (1 - self.ema_alpha) * self.filtered_dy

                        self.dx = raw_dx
                        self.dy = raw_dy
                        self.target_area = area
                        self.last_update_time = time.time()
                        return

            if time.time() - self.last_update_time > 1.0:
                self.dx = 0.0
                self.dy = 0.0
                self.filtered_dx = 0.0
                self.filtered_dy = 0.0
                self.target_area = 0.0

    def get_vision_errors(self):
        """Filtrelenmiş dx/dy döner (kontrol döngüsü için önerilen)."""
        with self.lock:
            has_lock = (time.time() - self.last_update_time) <= 1.0
            return self.filtered_dx, self.filtered_dy, self.target_area, has_lock


class TrackerController:
    def __init__(self, tracker_address: str = "udpin://0.0.0.0:14541", target_address: str = "udpin://0.0.0.0:14550"):
        self.tracker_address = tracker_address
        self.target_address = target_address

        self.tracker = System(port=50052)
        self.target = System(port=50053)

        # State variables
        self.tracker_pos = [0.0, 0.0, 0.0]
        self.tracker_vel = [0.0, 0.0, 0.0]
        self.tracker_yaw = 0.0  # YENİ: arka planda güncellenen heading
        self.target_pos = [0.0, 0.0, 0.0]
        self.target_vel = [0.0, 0.0, 0.0]

        # States: TAKEOFF, PURSUIT, VISUAL_TRACK, LOCKED
        self.state = "TAKEOFF"
        self.is_running = False

        # --- YENİ: kilitlenme (lock-on) parametreleri ---
        self.desired_distance = 5.0       # Hedeflenen sabit takip mesafesi (m)
        self.lock_deadband = 1.0          # +-1m içinde "kilitli sayılır"
        self.lock_dwell_required = 1.5    # Bu bantta kaç saniye kalırsa LOCKED'a geçilir
        self.lock_dwell_start = None      # Bant içine ne zaman girildiği
        self.locked_since = None

        self._prev_distance = None
        self._prev_distance_time = None

        rclpy.init(args=None)
        self.vision_node = TrackerVisionNode()
        self.ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.ros_thread.start()

        # YENİ: Durumu (state) canlı izleyebilmek için ROS2 topic yayını.
        # Terminalde: ros2 topic echo /tracker/status
        self.status_pub = self.vision_node.create_publisher(String, '/tracker/status', 10)
        self._last_status_time = 0.0

    def _spin_ros(self):
        rclpy.spin(self.vision_node)

    async def run(self):
        logger.info(f"Connecting to tracker drone at {self.tracker_address}...")
        await self.tracker.connect(system_address=self.tracker_address)
        async for state in self.tracker.core.connection_state():
            if state.is_connected:
                logger.info("Connected to tracker drone (Instance 1).")
                break

        logger.info(f"Connecting to target drone telemetry feed at {self.target_address}...")
        await self.target.connect(system_address=self.target_address)
        async for state in self.target.core.connection_state():
            if state.is_connected:
                logger.info("Connected to target drone telemetry stream.")
                break

        asyncio.create_task(self._track_telemetry())

        logger.info("Waiting for tracker drone to become armable...")
        async for health in self.tracker.telemetry.health():
            if health.is_armable:
                logger.info("Tracker drone is armable!")
                break
            await asyncio.sleep(1.0)

        logger.info("Waiting for target Cessna to reach stable loiter altitude (~50m)...")
        while True:
            target_alt = -self.target_pos[2]
            target_speed = math.sqrt(self.target_vel[0] ** 2 + self.target_vel[1] ** 2 + self.target_vel[2] ** 2)
            if target_alt > 40.0 and target_speed > 10.0:
                logger.info(f"Target Cessna stabilized (Alt: {target_alt:.1f}m, Speed: {target_speed:.1f}m/s). Engaging Takeoff.")
                break
            await asyncio.sleep(1.0)

        logger.info("Arming tracker drone...")
        await self.tracker.action.arm()

        current_yaw = 0.0
        async for heading_status in self.tracker.telemetry.heading():
            current_yaw = heading_status.heading_deg
            break

        await self.tracker.offboard.set_attitude(Attitude(0.0, 0.0, current_yaw, 0.0))

        try:
            await self.tracker.offboard.start()
            logger.info("Offboard mode started. Initiating forced takeoff...")
        except OffboardError as e:
            logger.error(f"Takeoff failed to start offboard: {e}")
            return

        logger.info("Climbing for 15 seconds (Full thrust, 15 deg pitch up)...")
        start_time = time.time()
        while time.time() - start_time < 15.0:
            await self.tracker.offboard.set_attitude(Attitude(0.0, 15.0, current_yaw, 1.0))
            await asyncio.sleep(0.1)

        logger.info("Forced takeoff complete. Transitioning to PURSUIT mode.")
        self.state = "PURSUIT"

        self.is_running = True
        await self._fsm_loop()

    async def _track_telemetry(self):
        """Asynchronously monitors telemetry of both aircraft (position, velocity, heading)."""

        async def monitor_tracker():
            async for pos_vel in self.tracker.telemetry.position_velocity_ned():
                self.tracker_pos = [pos_vel.position.north_m, pos_vel.position.east_m, pos_vel.position.down_m]
                self.tracker_vel = [pos_vel.velocity.north_m_s, pos_vel.velocity.east_m_s, pos_vel.velocity.down_m_s]

        async def monitor_target():
            async for pos_vel in self.target.telemetry.position_velocity_ned():
                self.target_pos = [pos_vel.position.north_m, pos_vel.position.east_m, pos_vel.position.down_m]
                self.target_vel = [pos_vel.velocity.north_m_s, pos_vel.velocity.east_m_s, pos_vel.velocity.down_m_s]

        async def monitor_heading():
            # YENİ: heading artık burada sürekli güncelleniyor,
            # kontrol döngüsü içinde tekrar tekrar subscribe edilmiyor.
            async for heading_status in self.tracker.telemetry.heading():
                self.tracker_yaw = heading_status.heading_deg

        await asyncio.gather(monitor_tracker(), monitor_target(), monitor_heading())

    async def _fsm_loop(self):
        while self.is_running:
            dx_geo = self.target_pos[0] - self.tracker_pos[0]
            dy_geo = self.target_pos[1] - self.tracker_pos[1]
            dz_geo = self.target_pos[2] - self.tracker_pos[2]
            distance = math.sqrt(dx_geo ** 2 + dy_geo ** 2 + dz_geo ** 2)

            # Mesafe değişim hızını (yaklaşma/uzaklaşma hızı) hesapla — damping için gerekli
            now = time.time()
            distance_rate = 0.0
            if self._prev_distance is not None and self._prev_distance_time is not None:
                dt = now - self._prev_distance_time
                if dt > 0:
                    distance_rate = (distance - self._prev_distance) / dt
            self._prev_distance = distance
            self._prev_distance_time = now

            # Emergency Collision Avoidance (Distance < 2.5m)
            if distance < 2.5:
                logger.warning(f"UYARI: Çok yakın mesafe! Distance: {distance:.2f}m. Yükseklik ofseti uygulanıyor (+10m).")
                jump_z = self.tracker_pos[2] - 10.0
                yaw_face = math.degrees(math.atan2(dy_geo, dx_geo)) % 360.0
                try:
                    await self.tracker.offboard.set_position_ned(
                        PositionNedYaw(self.tracker_pos[0], self.tracker_pos[1], jump_z, yaw_face)
                    )
                except OffboardError as e:
                    logger.error(f"Emergency jump failed: {e}")
                # Kilitlenme durumundaysak sıfırla, yeniden yaklaşmamız gerekecek
                self.lock_dwell_start = None
                self.locked_since = None
                await asyncio.sleep(0.5)
                continue

            tracker_speed = math.sqrt(self.tracker_vel[0] ** 2 + self.tracker_vel[1] ** 2 + self.tracker_vel[2] ** 2)
            if tracker_speed > 0.1:
                heading_x = self.tracker_vel[0] / tracker_speed
                heading_y = self.tracker_vel[1] / tracker_speed
                heading_z = self.tracker_vel[2] / tracker_speed
            else:
                heading_x, heading_y, heading_z = 1.0, 0.0, 0.0

            if distance > 0.1:
                los_x, los_y, los_z = dx_geo / distance, dy_geo / distance, dz_geo / distance
            else:
                los_x, los_y, los_z = 1.0, 0.0, 0.0

            dot_product = heading_x * los_x + heading_y * los_y + heading_z * los_z
            view_angle = math.degrees(math.acos(max(-1.0, min(1.0, dot_product))))

            dx, dy, target_area, has_lock = self.vision_node.get_vision_errors()

            target_speed = math.sqrt(self.target_vel[0] ** 2 + self.target_vel[1] ** 2 + self.target_vel[2] ** 2)

            # ---------------- SÜREKLİ DURUM GÖSTERGESİ (YENİ) ----------------
            # State ne olursa olsun, her ~0.5 saniyede tek satırlık net bir
            # durum çıktısı basılır ve /tracker/status topic'ine yayınlanır.
            # Bu sayede "kilitli mi değil mi" sorusunu terminalden ya da
            # `ros2 topic echo /tracker/status` ile anında görebilirsin.
            if now - self._last_status_time > 0.5:
                self._last_status_time = now
                lock_tag = "🔒 KİLİTLİ" if self.state == "LOCKED" else ("👁 GÖRSEL" if self.state == "VISUAL_TRACK" else "🔭 ARIYOR")
                status_line = (f"[DURUM={self.state}] {lock_tag} | mesafe={distance:.2f}m "
                                f"(hedef=5.0m, hata={distance - self.desired_distance:+.2f}m) | "
                                f"has_lock={has_lock} | tracker_hız={tracker_speed:.1f}m/s target_hız={target_speed:.1f}m/s")
                logger.info(status_line)
                try:
                    self.status_pub.publish(String(data=status_line))
                except Exception:
                    pass

            # ---------------- STATE MACHINE TRANSITIONS ----------------
            if self.state == "PURSUIT":
                if distance < 20.0 and has_lock:
                    self.state = "VISUAL_TRACK"
                    self.lock_dwell_start = None
                    logger.info("=" * 50)
                    logger.info("GÖRSEL KİLİT ALINDI! VISUAL_TRACK moduna geçiliyor")
                    logger.info("=" * 50)

            elif self.state == "VISUAL_TRACK":
                if distance > 35.0 or view_angle > 45.0 or not has_lock:
                    self.state = "PURSUIT"
                    self.lock_dwell_start = None
                    logger.info("=" * 50)
                    logger.info("GÖRSEL KİLİT KAYBEDİLDİ! PURSUIT moduna dönülüyor")
                    logger.info("=" * 50)
                else:
                    # YENİ: 5m hedef mesafesine yakınsayıp bunu belirli bir süre
                    # koruyorsak, kararlı "LOCKED" (kilitli/stabil takip) durumuna geç.
                    d_error = abs(distance - self.desired_distance)
                    if d_error <= self.lock_deadband and has_lock:
                        if self.lock_dwell_start is None:
                            self.lock_dwell_start = now
                        elif now - self.lock_dwell_start >= self.lock_dwell_required:
                            self.state = "LOCKED"
                            self.locked_since = now
                            logger.info("=" * 50)
                            logger.info(f"5m MESAFEDE STABİLİZASYON SAĞLANDI! LOCKED moduna geçiliyor (distance={distance:.2f}m)")
                            logger.info("=" * 50)
                    else:
                        self.lock_dwell_start = None

            elif self.state == "LOCKED":
                # LOCKED'dan çıkış eşiklerini kasıtlı olarak VISUAL_TRACK'e göre
                # daha gevşek tuttuk: kısa süreli gürültüde formasyonu bozmasın.
                if not has_lock:
                    # Görsel kilit anlık kaybolduysa hemen düşme, kısa süre tolere et
                    if now - self.vision_node.last_update_time > 1.5:
                        self.state = "PURSUIT"
                        self.locked_since = None
                        logger.info("LOCKED: görsel kilit uzun süre kayboldu, PURSUIT'e dönülüyor")
                elif distance > 15.0 or view_angle > 45.0:
                    self.state = "VISUAL_TRACK"
                    self.lock_dwell_start = None
                    self.locked_since = None
                    logger.info(f"LOCKED: mesafe/açı toleransı aşıldı (distance={distance:.2f}m, view_angle={view_angle:.1f}), VISUAL_TRACK'e dönülüyor")

            # ---------------- EXECUTION LOGIC ----------------
            if self.state == "PURSUIT":
                if not hasattr(self, 'last_log_time'):
                    self.last_log_time = time.time()
                if time.time() - self.last_log_time > 1.0:
                    logger.info(f"PURSUIT: Distance to target: {distance:.1f}m, Closing in...")
                    self.last_log_time = time.time()

                v_max = 22.0
                tti = distance / v_max if distance > 0.1 else 0.0
                tti = min(3.0, tti)

                intercept_x = self.target_pos[0] + self.target_vel[0] * tti
                intercept_y = self.target_pos[1] + self.target_vel[1] * tti
                intercept_z = self.target_pos[2]

                yaw = math.degrees(math.atan2(intercept_y - self.tracker_pos[1], intercept_x - self.tracker_pos[0])) % 360.0

                try:
                    await self.tracker.offboard.set_position_ned(
                        PositionNedYaw(intercept_x, intercept_y, intercept_z, yaw)
                    )
                except OffboardError as e:
                    logger.error(f"Error sending intercept setpoint: {e}")

            elif self.state == "VISUAL_TRACK":
                if not hasattr(self, 'last_log_time'):
                    self.last_log_time = time.time()
                if time.time() - self.last_log_time > 1.0:
                    logger.info(f"VISUAL_TRACK: Distance: {distance:.1f}m, yaklaşılıyor... (yaw_err: {dx:.2f})")
                    self.last_log_time = time.time()

                await self._closing_control(dx, dy, dz_geo, distance, target_speed)

            elif self.state == "LOCKED":
                if not hasattr(self, 'last_log_time'):
                    self.last_log_time = time.time()
                if time.time() - self.last_log_time > 1.0:
                    logger.info(f"LOCKED: 5m formasyon korunuyor (Distance: {distance:.2f}m)")
                    self.last_log_time = time.time()

                await self._locked_hold_control(dx, dy, dz_geo, distance, distance_rate, target_speed)

            await asyncio.sleep(0.05)  # 20 Hz loop

    async def _closing_control(self, dx, dy, dz_geo, distance, target_speed):
        """VISUAL_TRACK: hedefe 5m'ye kadar aktif olarak yaklaşma kontrolcüsü.
        (Daha yüksek kazançlar - hızlı yakınsama önceliklidir.)"""
        kp_yaw = 35.0
        kp_z_vision = 15.0
        kp_z_geo = 0.4  # gerçek yükseklik farkından feedforward katkısı

        desired_distance = self.desired_distance
        d_error = distance - desired_distance

        # KRİTİK DÜZELTME: sabit "16.0 m/s hedef hızı" varsayımı yerine,
        # hedefin telemetriden okunan GERÇEK anlık hızı feedforward olarak
        # kullanılıyor. Eskiden hedef gerçek hızı 16'dan farklıysa (ör. 19-20 m/s)
        # tracker hiçbir zaman yakalayamıyor, mesafe sürekli açılıyordu.
        if target_speed < 1.0:
            target_speed = 16.0  # hedef telemetrisi henüz gelmediyse güvenli varsayım

        kp_x = 1.5
        vx = target_speed + kp_x * d_error
        lower_bound = max(12.0, target_speed - 8.0)
        upper_bound = min(26.0, target_speed + 10.0)
        vx = max(lower_bound, min(upper_bound, vx))

        yaw_rate = kp_yaw * dx
        # Dikey komut: vision hatası + gerçek geometrik fark birlikte (daha dayanıklı)
        vz = kp_z_vision * dy + kp_z_geo * dz_geo

        target_yaw = (self.tracker_yaw + yaw_rate * 0.05) % 360.0

        yaw_rad = math.radians(target_yaw)
        vn = vx * math.cos(yaw_rad)
        ve = vx * math.sin(yaw_rad)

        try:
            await self.tracker.offboard.set_velocity_ned(
                VelocityNedYaw(vn, ve, vz, target_yaw)
            )
        except OffboardError as e:
            logger.error(f"Error sending visual tracking setpoint: {e}")

    async def _locked_hold_control(self, dx, dy, dz_geo, distance, distance_rate, target_speed):
        """LOCKED: 5m'de kararlı (stabil) formasyon takibi.
        PD kontrolcü + düşük kazançlar -> savrulmayı/aşmayı (overshoot) önler."""
        desired_distance = self.desired_distance
        d_error = distance - desired_distance

        # KRİTİK DÜZELTME: eskiden taban hız sabit 16.0 idi ve LOCKED modunda
        # bu değer +-2 m/s'lik dar bir bantla (15-18) sınırlıydı. Hedefin
        # gerçek hızı bu bandın dışındaysa (örn. 20 m/s), tracker asla
        # dengeye giremiyor ve mesafe yavaşça açılıp gidiyordu — bildirdiğin
        # "5-6m -> 40m -> 20m" savrulmasının sebebi tam olarak buydu.
        # Şimdi taban hız = hedefin GERÇEK anlık hızı; P+D terimleri sadece
        # küçük mesafe sapmasını düzeltmek için kullanılıyor.
        if target_speed < 1.0:
            target_speed = 16.0

        # --- Boyuna hız: PD kontrol (P + D damping) ---
        kp_x = 1.0   # closing_control'e göre daha düşük -> daha yumuşak
        kd_x = 0.6   # mesafe değişim hızını sönümler, osilasyonu engeller
        vx = target_speed + kp_x * d_error + kd_x * distance_rate
        lower_bound = max(12.0, target_speed - 5.0)
        upper_bound = min(26.0, target_speed + 6.0)
        vx = max(lower_bound, min(upper_bound, vx))

        # --- Yaw: daha düşük kazanç, filtrelenmiş dx kullanılıyor ---
        kp_yaw = 18.0
        yaw_rate = kp_yaw * dx
        yaw_rate = max(-20.0, min(20.0, yaw_rate))  # ani dönüşleri sınırla
        target_yaw = (self.tracker_yaw + yaw_rate * 0.05) % 360.0

        # --- Dikey: vision + geometrik fark birlikte, düşük kazanç ---
        kp_z_vision = 8.0
        kp_z_geo = 0.6
        vz = kp_z_vision * dy + kp_z_geo * dz_geo
        vz = max(-3.0, min(3.0, vz))  # ani irtifa değişimlerini sınırla

        yaw_rad = math.radians(target_yaw)
        vn = vx * math.cos(yaw_rad)
        ve = vx * math.sin(yaw_rad)

        try:
            await self.tracker.offboard.set_velocity_ned(
                VelocityNedYaw(vn, ve, vz, target_yaw)
            )
        except OffboardError as e:
            logger.error(f"Error sending locked-hold setpoint: {e}")


if __name__ == "__main__":
    controller = TrackerController(tracker_address="udpin://0.0.0.0:14541", target_address="udpin://0.0.0.0:14550")
    try:
        asyncio.run(controller.run())
    except KeyboardInterrupt:
        logger.info("Tracker controller stopped by user.")
    finally:
        rclpy.shutdown()