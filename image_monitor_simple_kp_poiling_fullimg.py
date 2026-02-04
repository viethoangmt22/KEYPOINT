#!/usr/bin/env python3
"""
image_monitor_simple_kp_with_gui.py - Angle Monitor with GUI Display
Tích hợp GUI hiển thị kết quả tương tự detect_fixed_roi.py
"""

import os
import time
import cv2
import math
import threading
import queue
import argparse
import traceback
import pandas as pd
import numpy as np
import shutil
from pathlib import Path
from datetime import datetime
from collections import deque

try:
    import yaml
except:
    yaml = None

try:
    import serial
except:
    serial = None

try:
    from ultralytics import YOLO
except:
    YOLO = None


class GUIDisplay:
    """Quản lý hiển thị GUI với OpenCV"""
    def __init__(self, window_name="Angle Detection Monitor", max_history=5):
        self.window_name = window_name
        self.current_image = None
        self.current_info = {}
        self.history = deque(maxlen=max_history)
        self.lock = threading.Lock()
        self.is_running = False
        self.paused = False
        
        # Thống kê
        self.total_ok = 0
        self.total_ng = 0
        self.total_processed = 0
        
        # Màu sắc
        self.color_ok = (0, 255, 0)      # Xanh lá
        self.color_ng = (0, 0, 255)      # Đỏ
        self.color_roi = (255, 255, 0)   # Cyan
        self.color_kp = (0, 255, 255)    # Yellow
        self.color_line = (255, 0, 255)  # Magenta
        
    def start(self):
        """Khởi tạo cửa sổ"""
        self.is_running = True
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        print(f"✅ GUI window '{self.window_name}' started")
        
    def draw_results(self, image, roi_results, final_result):
        """Vẽ kết quả lên ảnh - keypoints và góc"""
        result_img = image.copy()
        
        # Vẽ từng ROI
        for roi_info in roi_results:
            roi_bbox = roi_info['roi_bbox']
            result = roi_info['result']
            roi_id = roi_info['roi_id']
            
            # Màu theo kết quả
            color = self.color_ok if result == "OK" else self.color_ng
            
            # Vẽ ROI bbox
            x1, y1, x2, y2 = roi_bbox
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
            
            # Vẽ ROI ID
            cv2.putText(result_img, roi_id, 
                       (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, color, 2)
            
            # Vẽ keypoints và góc nếu có
            detections = roi_info.get('detections', [])
            for det in detections:
                # Vẽ bbox detection
                det_bbox = det.get('bbox')
                if det_bbox:
                    dx1, dy1, dx2, dy2 = det_bbox
                    cv2.rectangle(result_img, (dx1, dy1), (dx2, dy2), (200, 200, 100), 1)
                
                # Vẽ keypoints
                kps = det.get('keypoints', [])
                if len(kps) > 0:
                    # Vẽ tất cả keypoints
                    for i, (kx, ky) in enumerate(kps):
                        cv2.circle(result_img, (int(kx), int(ky)), 3, self.color_kp, -1)
                        cv2.putText(result_img, str(i), 
                                   (int(kx)+5, int(ky)-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.4, self.color_kp, 1)
                    
                    # Vẽ đường nối giữa 2 keypoints được sử dụng
                    kp_idx_1 = det.get('keypoint_idx_1')
                    kp_idx_2 = det.get('keypoint_idx_2')
                    
                    if kp_idx_1 is not None and kp_idx_2 is not None:
                        if kp_idx_1 < len(kps) and kp_idx_2 < len(kps):
                            kp1 = kps[kp_idx_1]
                            kp2 = kps[kp_idx_2]
                            
                            # Vẽ đường nối với mũi tên (từ kp1 → kp2)
                            cv2.arrowedLine(result_img, 
                                   (int(kp1[0]), int(kp1[1])),
                                   (int(kp2[0]), int(kp2[1])),
                                   self.color_line, 2, tipLength=0.3)
                            
                            # Vẽ góc
                            angle = det.get('angle')
                            if angle is not None:
                                # Vẽ góc ở giữa 2 keypoints
                                mid_x = int((kp1[0] + kp2[0]) / 2)
                                mid_y = int((kp1[1] + kp2[1]) / 2)
                                
                                angle_text = f"{angle:.1f}°"
                                cv2.putText(result_img, angle_text,
                                           (mid_x, mid_y-10),
                                           cv2.FONT_HERSHEY_SIMPLEX,
                                           0.6, self.color_line, 2)
                
                # Vẽ thông tin góc và kết quả
                angle_check_result = det.get('angle_check_result', '')
                if angle_check_result:
                    expected = det.get('expected_angle', 0)
                    tolerance = det.get('angle_tolerance', 0)
                    actual = det.get('angle', 0)
                    
                    info_text = f"Exp:{expected}±{tolerance} Act:{actual:.1f} -> {angle_check_result}"
                    text_color = self.color_ok if angle_check_result == "OK" else self.color_ng
                    
                    # Vẽ text box
                    if det_bbox:
                        cv2.putText(result_img, info_text,
                                   (dx1, dy2+20),
                                   cv2.FONT_HERSHEY_SIMPLEX,
                                   0.4, text_color, 1)
        
        return result_img
    
    def update(self, image, roi_results, final_result, filename=""):
        """Cập nhật hiển thị với kết quả mới"""
        with self.lock:
            # Vẽ kết quả
            display_img = self.draw_results(image, roi_results, final_result)
            
            # Vẽ bảng thông tin
            self._draw_info_panel(display_img, filename, final_result, roi_results)
            
            # Lưu ảnh hiện tại
            self.current_image = display_img
            
            # Cập nhật thống kê
            self.total_processed += 1
            if final_result == "OK":
                self.total_ok += 1
            else:
                self.total_ng += 1
            
            # Lưu lịch sử
            self.history.append({
                'filename': filename,
                'result': final_result,
                'timestamp': datetime.now().strftime('%H:%M:%S'),
                'roi_count': len(roi_results)
            })
    
    def _draw_info_panel(self, img, filename, final_result, roi_results):
        """Vẽ bảng thông tin"""
        h, w = img.shape[:2]
        panel_height = 150
        panel_y = h - panel_height
        
        # Vẽ nền panel (bán trong suốt)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, panel_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
        
        # Thông tin chính
        y_offset = panel_y + 25
        line_height = 25
        
        # Dòng 1: Tên file và kết quả
        result_color = self.color_ok if final_result == "OK" else self.color_ng
        cv2.putText(img, f"File: {filename}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        cv2.putText(img, f"Result: {final_result}", 
                   (w-200, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, result_color, 2)
        
        # Dòng 2: Thống kê
        y_offset += line_height
        stats_text = f"Total: {self.total_processed} | OK: {self.total_ok} | NG: {self.total_ng}"
        if self.total_processed > 0:
            success_rate = self.total_ok / self.total_processed * 100
            stats_text += f" | Success: {success_rate:.1f}%"
        cv2.putText(img, stats_text, 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1)
        
        # Dòng 3: Chi tiết ROI
        y_offset += line_height
        roi_summary = []
        for roi in roi_results:
            roi_id = roi['roi_id']
            result = roi['result']
            det_count = len(roi.get('detections', []))
            
            # Lấy thông tin góc nếu có
            angle_info = ""
            for det in roi.get('detections', []):
                angle = det.get('angle')
                if angle is not None:
                    angle_info = f"{angle:.1f}°"
                    break
            
            if angle_info:
                roi_summary.append(f"{roi_id}:{result}({angle_info})")
            else:
                roi_summary.append(f"{roi_id}:{result}({det_count})")
        
        roi_text = "ROI: " + " | ".join(roi_summary) if roi_summary else "ROI: None"
        cv2.putText(img, roi_text, 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.4, (200, 200, 200), 1)
        
        # Dòng 4: Hướng dẫn
        y_offset += line_height
        help_text = "Press: [SPACE] Pause | [R] Reset Stats | [S] Screenshot | [Q] Quit"
        cv2.putText(img, help_text, 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.4, (150, 150, 150), 1)
        
        # Hiển thị trạng thái PAUSED nếu đang tạm dừng
        if self.paused:
            cv2.putText(img, "PAUSED", 
                       (w//2 - 80, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.5, (0, 255, 255), 3)
    
    def show(self, wait_time=1):
        """Hiển thị cửa sổ và xử lý phím bấm"""
        with self.lock:
            if self.current_image is not None:
                cv2.imshow(self.window_name, self.current_image)
        
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'):
            return 'quit'
        elif key == ord(' '):  # Space bar
            self.paused = not self.paused
            print(f"⏸️  {'Paused' if self.paused else 'Resumed'}")
            return 'pause'
        elif key == ord('r'):
            self.reset_stats()
            return 'reset'
        elif key == ord('s'):
            self.save_screenshot()
            return 'screenshot'
        
        return None
    
    def reset_stats(self):
        """Reset thống kê"""
        with self.lock:
            self.total_ok = 0
            self.total_ng = 0
            self.total_processed = 0
            self.history.clear()
            print("📊 Statistics reset")
    
    def save_screenshot(self):
        """Lưu screenshot"""
        with self.lock:
            if self.current_image is not None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, self.current_image)
                print(f"📸 Screenshot saved: {filename}")
    
    def close(self):
        """Đóng cửa sổ"""
        self.is_running = False
        cv2.destroyAllWindows()
        print("✅ GUI window closed")


class SimpleSerialSender:
    """Đơn giản hóa - chỉ gửi kết quả ra COM với auto-reconnect"""
    def __init__(self, port=None, baudrate=9600, timeout=1.0, auto_reconnect=True, reconnect_interval=5.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.auto_reconnect = auto_reconnect
        self.reconnect_interval = reconnect_interval
        self.serial_conn = None
        self.last_reconnect_attempt = 0
        self.is_connected = False
        
        if port and serial:
            self._connect()
        elif not port:
            print("ℹ️  No COM port specified - running in simulation mode")
        elif not serial:
            print("⚠️ pyserial not installed. Run: pip install pyserial")
    
    def _connect(self):
        """Kết nối tới COM port"""
        try:
            if self.serial_conn:
                try:
                    self.serial_conn.close()
                except:
                    pass
                self.serial_conn = None
            
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout
            )
            self.is_connected = True
            print(f"✅ COM Port opened: {self.port} @ {self.baudrate}")
            return True
        except Exception as e:
            self.is_connected = False
            print(f"❌ Cannot open COM port {self.port}: {e}")
            return False
    
    def _try_reconnect(self):
        """Thử kết nối lại nếu cần"""
        current_time = time.time()
        
        if current_time - self.last_reconnect_attempt < self.reconnect_interval:
            return False
        
        self.last_reconnect_attempt = current_time
        print(f"🔄 Attempting to reconnect to {self.port}...")
        return self._connect()
    
    def send(self, message):
        """Gửi message ra COM với auto-reconnect"""
        if not self.port:
            print(f"📤 [Simulated] Send: {message}")
            return True
        
        if not serial:
            print(f"📤 [No pyserial] Send: {message}")
            return False
        
        if not self.is_connected and self.auto_reconnect:
            if not self._try_reconnect():
                print(f"⚠️  COM not connected, message queued: {message}")
                return False
        
        try:
            if not self.serial_conn:
                raise Exception("Serial connection not available")
            
            msg = f"{message}\n"
            self.serial_conn.write(msg.encode('utf-8'))
            self.serial_conn.flush()
            print(f"📤 Sent to COM: {message}")
            return True
            
        except Exception as e:
            print(f"❌ Send error: {e}")
            self.is_connected = False
            
            if self.auto_reconnect:
                print("🔄 Connection lost, attempting immediate reconnect...")
                if self._try_reconnect():
                    try:
                        msg = f"{message}\n"
                        self.serial_conn.write(msg.encode('utf-8'))
                        self.serial_conn.flush()
                        print(f"📤 Sent to COM (after reconnect): {message}")
                        return True
                    except:
                        print(f"❌ Failed to send after reconnect")
                        return False
            
            return False
    
    def close(self):
        """Đóng COM port"""
        if self.serial_conn:
            try:
                self.serial_conn.close()
                self.is_connected = False
                print("✅ COM Port closed")
            except:
                pass


class ImageWatcher:
    """Theo dõi folder bằng polling và đẩy ảnh vào queue"""
    def __init__(self, watch_folder, image_queue, copy_to_temp=True, temp_dir='processing_temp', 
                 wait_for_write=True, max_wait_time=5.0, retry_interval=0.1, poll_interval=0.5):
        self.watch_folder = watch_folder
        self.image_queue = image_queue
        self.processed_files = {}  # filepath -> mtime
        self.copy_to_temp = copy_to_temp
        self.temp_dir = Path(temp_dir)
        self.wait_for_write = wait_for_write
        self.max_wait_time = max_wait_time
        self.retry_interval = retry_interval
        self.poll_interval = poll_interval
        self.running = False
        
        if self.copy_to_temp:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            print(f"📁 Temp processing directory: {self.temp_dir}")
    
    def _wait_file_ready(self, filepath, max_wait=5.0, interval=0.1):
        """Đợi file được ghi xong và sẵn sàng đọc"""
        start_time = time.time()
        last_size = -1
        stable_count = 0
        
        while time.time() - start_time < max_wait:
            try:
                if not os.path.exists(filepath):
                    time.sleep(interval)
                    continue
                
                current_size = os.path.getsize(filepath)
                
                if current_size == last_size and current_size > 0:
                    stable_count += 1
                    if stable_count >= 2:
                        try:
                            with open(filepath, 'rb') as f:
                                f.read(1)
                            return True
                        except (PermissionError, IOError):
                            time.sleep(interval)
                            continue
                else:
                    stable_count = 0
                    last_size = current_size
                
                time.sleep(interval)
            except Exception as e:
                time.sleep(interval)
        
        return False
    
    def _instant_copy_with_retry(self, src_path, max_retries=10):
        """Copy ảnh với retry khi bị lock"""
        filename = os.path.basename(src_path)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        temp_filename = f"{timestamp}_{filename}"
        temp_path = self.temp_dir / temp_filename
        
        if self.wait_for_write:
            if not self._wait_file_ready(src_path, self.max_wait_time, self.retry_interval):
                print(f"   ⚠️ File not ready after {self.max_wait_time}s, attempting copy anyway...")
        
        for attempt in range(max_retries):
            try:
                shutil.copy2(src_path, temp_path)
                return str(temp_path), True
            except (PermissionError, IOError) as e:
                if attempt < max_retries - 1:
                    time.sleep(self.retry_interval)
                else:
                    print(f"   ❌ Failed to copy after {max_retries} attempts: {e}")
                    return None, False
        
        return None, False
    
    def process_new_file(self, filepath, filename):
        """Xử lý file mới được phát hiện"""
        print(f"\n📸 New image detected: {filename}")

        if self.copy_to_temp:
            temp_path, success = self._instant_copy_with_retry(filepath)
            if success:
                self.image_queue.put({
                    'path': temp_path,
                    'original_path': filepath,
                    'filename': filename,
                    'is_temp': True
                })
                print(f"   📋 Copied to temp & queued for processing")
            else:
                print(f"   ❌ Failed to copy, skipping...")
        else:
            self.image_queue.put({
                'path': filepath,
                'original_path': filepath,
                'filename': filename,
                'is_temp': False
            })
    
    def scan_folder(self):
        """Scan folder để tìm file mới hoặc đã thay đổi"""
        if not os.path.isdir(self.watch_folder):
            return
        
        current_files = {}
        
        try:
            for filename in os.listdir(self.watch_folder):
                filepath = os.path.join(self.watch_folder, filename)
                
                if not os.path.isfile(filepath):
                    continue
                
                ext = os.path.splitext(filename)[1].lower()
                if ext not in ['.jpg', '.jpeg', '.png', '.bmp']:
                    continue
                
                try:
                    mtime = os.path.getmtime(filepath)
                    current_files[filepath] = mtime
                    
                    # Check if new or modified
                    if filepath not in self.processed_files or mtime > self.processed_files[filepath]:
                        # Wait for file to be stable
                        time.sleep(0.3)
                        
                        try:
                            new_mtime = os.path.getmtime(filepath)
                            if new_mtime == mtime:  # File is stable
                                self.process_new_file(filepath, filename)
                                self.processed_files[filepath] = mtime
                            else:
                                # File still being written
                                current_files[filepath] = new_mtime
                        except:
                            pass
                except:
                    continue
            
            # Update processed list (remove deleted files)
            self.processed_files = current_files.copy()
            
        except Exception as e:
            print(f"⚠️ Scan error: {e}")
    
    def start(self):
        """Bắt đầu theo dõi folder"""
        self.running = True
        
        # Initial scan - mark existing files as processed
        if os.path.isdir(self.watch_folder):
            for filename in os.listdir(self.watch_folder):
                filepath = os.path.join(self.watch_folder, filename)
                if not os.path.isfile(filepath):
                    continue
                ext = os.path.splitext(filename)[1].lower()
                if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                    try:
                        mtime = os.path.getmtime(filepath)
                        self.processed_files[filepath] = mtime
                    except:
                        pass
            print(f"Initial scan: {len(self.processed_files)} existing images found")
    
    def run(self):
        """Main polling loop"""
        while self.running:
            self.scan_folder()
            time.sleep(self.poll_interval)
    
    def stop(self):
        """Dừng theo dõi"""
        self.running = False


class AngleDetector:
    """Detector kiểm tra góc của keypoints trong ROI"""
    def __init__(self, csv_file, models_dir='models'):
        self.models_dir = Path(models_dir)
        self.models = {}
        
        print(f"\n📋 Loading ROI config from CSV: {csv_file}")
        self.roi_config = pd.read_csv(csv_file)
        print(f"   ✅ Loaded {len(self.roi_config)} ROI configurations")
        
        self._load_models()
    
    def _load_models(self):
        """Load tất cả models cần thiết"""
        unique_models = self.roi_config['model_name'].unique()
        
        print(f"\n🤖 Loading {len(unique_models)} unique models...")
        
        for model_name in unique_models:
            model_path = self.models_dir / f"{model_name}.pt"
            
            if not model_path.exists():
                print(f"   ❌ Model not found: {model_path}")
                continue
            
            try:
                if YOLO is None:
                    raise RuntimeError("Ultralytics not installed. Run: pip install ultralytics")
                
                model = YOLO(str(model_path))
                self.models[model_name] = model
                print(f"   ✅ Loaded model: {model_name}")
            except Exception as e:
                print(f"   ❌ Failed to load {model_name}: {e}")
    
    def _calculate_angle(self, kp1, kp2):
        """Tính góc giữa 2 keypoints so với trục ngang"""
        dx = kp2[0] - kp1[0]
        dy = kp2[1] - kp1[1]
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)
        
        if angle_deg < 0:
            angle_deg += 360
        
        return angle_deg
    
    def _check_angle(self, actual_angle, expected_angle, tolerance):
        """Kiểm tra góc có nằm trong khoảng cho phép không"""
        diff = abs(actual_angle - expected_angle)
        
        if diff > 180:
            diff = 360 - diff
        
        return diff <= tolerance
    
    def detect(self, image):
        """Phát hiện và kiểm tra góc trên ảnh"""
        roi_results = []
        
        for idx, row in self.roi_config.iterrows():
            roi_id = row['roi_id']
            model_name = row['model_name']
            class_id = int(row['class_id'])
            x_min = int(row['x_min'])
            y_min = int(row['y_min'])
            x_max = int(row['x_max'])
            y_max = int(row['y_max'])
            confidence = float(row['confidence'])
            kp_idx_1 = int(row['keypoint_idx_1'])
            kp_idx_2 = int(row['keypoint_idx_2'])
            expected_angle = float(row['expected_angle'])
            angle_tolerance = float(row['angle_tolerance'])
            
            if model_name not in self.models:
                print(f"   ⚠️ Model {model_name} not loaded, skipping ROI {roi_id}")
                continue
            
            model = self.models[model_name]
            
            roi_image = image[y_min:y_max, x_min:x_max]
            
            try:
                results = model.predict(roi_image, conf=confidence, verbose=False)
                
                detections = []
                roi_result = "OK"
                
                for result in results:
                    boxes = result.boxes
                    keypoints = result.keypoints
                    
                    if keypoints is None or boxes is None:
                        continue
                    
                    for box_idx, box in enumerate(boxes):
                        cls = int(box.cls[0])
                        
                        if cls != class_id:
                            continue
                        
                        conf = float(box.conf[0])
                        xyxy = box.xyxy[0].cpu().numpy()
                        
                        det_bbox = [
                            int(xyxy[0]) + x_min,
                            int(xyxy[1]) + y_min,
                            int(xyxy[2]) + x_min,
                            int(xyxy[3]) + y_min
                        ]
                        
                        kps = keypoints.xy[box_idx].cpu().numpy()
                        
                        kps_absolute = []
                        for kp in kps:
                            kps_absolute.append([kp[0] + x_min, kp[1] + y_min])
                        
                        if kp_idx_1 >= len(kps_absolute) or kp_idx_2 >= len(kps_absolute):
                            print(f"   ⚠️ Keypoint index out of range for ROI {roi_id}")
                            continue
                        
                        kp1 = kps_absolute[kp_idx_1]
                        kp2 = kps_absolute[kp_idx_2]
                        
                        angle = self._calculate_angle(kp1, kp2)
                        
                        angle_ok = self._check_angle(angle, expected_angle, angle_tolerance)
                        angle_check_result = "OK" if angle_ok else "NG"
                        
                        if not angle_ok:
                            roi_result = "NG"
                        
                        detections.append({
                            'bbox': det_bbox,
                            'conf': conf,
                            'keypoints': kps_absolute,
                            'keypoint_idx_1': kp_idx_1,
                            'keypoint_idx_2': kp_idx_2,
                            'angle': angle,
                            'expected_angle': expected_angle,
                            'angle_tolerance': angle_tolerance,
                            'angle_check_result': angle_check_result
                        })
                
                if len(detections) == 0:
                    roi_result = "NG"
                
                roi_results.append({
                    'roi_id': roi_id,
                    'roi_bbox': [x_min, y_min, x_max, y_max],
                    'detections': detections,
                    'result': roi_result
                })
            
            except Exception as e:
                print(f"   ❌ Error detecting in ROI {roi_id}: {e}")
                traceback.print_exc()
                roi_results.append({
                    'roi_id': roi_id,
                    'roi_bbox': [x_min, y_min, x_max, y_max],
                    'detections': [],
                    'result': "NG"
                })
        
        final_result = "OK" if all(r['result'] == "OK" for r in roi_results) else "NG"
        
        return final_result, roi_results


class SimpleAngleMonitor:
    """Monitor đơn giản với GUI"""
    def __init__(self, config):
        self.config = config
        self.running = False
        self.image_queue = queue.Queue()
        
        # Detector
        csv_file = config['csv_file']
        models_dir = config.get('processing', {}).get('models_dir', 'models')
        self.detector = AngleDetector(csv_file, models_dir)
        
        # GUI Display
        self.gui = GUIDisplay(window_name="Angle Detection Monitor")
        
        # Serial sender
        com_config = config.get('com_output', {})
        self.serial_sender = SimpleSerialSender(
            port=com_config.get('port'),
            baudrate=com_config.get('baudrate', 9600),
            timeout=com_config.get('timeout', 1.0),
            auto_reconnect=com_config.get('auto_reconnect', True),
            reconnect_interval=com_config.get('reconnect_interval', 5.0)
        )
        
        # Watcher
        watch_folder = config['watch_folder']
        processing_config = config.get('processing', {})
        
        self.instant_copy = processing_config.get('instant_copy', True)
        self.temp_dir = processing_config.get('temp_dir', 'processing_temp')
        self.cleanup_temp = processing_config.get('cleanup_temp', True)
        self.poll_interval = processing_config.get('poll_interval', 0.5)
        
        self.watcher = ImageWatcher(
            watch_folder,
            self.image_queue,
            copy_to_temp=self.instant_copy,
            temp_dir=self.temp_dir,
            wait_for_write=True,
            max_wait_time=processing_config.get('max_wait_time', 5.0),
            retry_interval=processing_config.get('retry_interval', 0.1),
            poll_interval=self.poll_interval
        )
        
        # Thread for watching
        self.watcher_thread = None
        
        # Output
        self.output_dir = Path(processing_config.get('output_dir', 'results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.delete_after_process = processing_config.get('delete_after_process', False)
        
        print(f"\n📁 Watch folder: {watch_folder}")
        print(f"📁 Output folder: {self.output_dir}")
        print(f"⏱️  Poll interval: {self.poll_interval}s")
    
    def process_image(self, image_info):
        """Xử lý một ảnh"""
        image_path = image_info['path']
        original_path = image_info['original_path']
        filename = image_info['filename']
        is_temp = image_info['is_temp']
        
        try:
            # Đọc ảnh
            image = cv2.imread(image_path)
            if image is None:
                print(f"   ❌ Cannot read image: {image_path}")
                return
            
            # Phát hiện
            final_result, roi_results = self.detector.detect(image)
            
            # Hiển thị GUI
            self.gui.update(image, roi_results, final_result, filename)
            
            # Gửi COM
            self.serial_sender.send(final_result)
            
            # Lưu kết quả
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"{timestamp}_{final_result}_{filename}"
            output_path = self.output_dir / output_filename
            
            # Vẽ kết quả (giống GUI, không có info panel)
            result_image = self.gui.draw_results(image, roi_results, final_result)
            cv2.imwrite(str(output_path), result_image)
            
            print(f"   ✅ Result: {final_result}")
            print(f"   💾 Saved: {output_path}")
            
            # Xóa file tạm
            if is_temp and self.cleanup_temp:
                try:
                    os.remove(image_path)
                except:
                    pass
            
            # Xóa file gốc
            if self.delete_after_process:
                try:
                    os.remove(original_path)
                except:
                    pass
        
        except Exception as e:
            print(f"   ❌ Processing error: {e}")
            traceback.print_exc()
    
    def start(self):
        """Bắt đầu monitor"""
        self.running = True
        
        print("\n" + "="*60)
        print("🚀 STARTING ANGLE DETECTION MONITOR WITH GUI")
        print("="*60)
        
        # Khởi động GUI
        self.gui.start()
        
        # Khởi động watcher
        self.watcher.start()
        self.watcher_thread = threading.Thread(target=self.watcher.run, daemon=True)
        self.watcher_thread.start()
        print("👁️  Watching for new images...")
        
        # Vòng lặp chính
        try:
            while self.running:
                # Xử lý phím bấm
                action = self.gui.show(wait_time=10)
                
                if action == 'quit':
                    print("\n🛑 Quit requested")
                    break
                
                # Nếu đang pause, bỏ qua xử lý ảnh
                if self.gui.paused:
                    continue
                
                # Xử lý ảnh từ queue
                try:
                    image_info = self.image_queue.get(timeout=0.1)
                    self.process_image(image_info)
                except queue.Empty:
                    continue
        
        except KeyboardInterrupt:
            print("\n⚠️ Interrupted by user")
        
        finally:
            self.stop()
    
    def stop(self):
        """Dừng monitor"""
        self.running = False
        
        print("\n🛑 Stopping...")
        
        # Dừng watcher
        self.watcher.stop()
        if self.watcher_thread and self.watcher_thread.is_alive():
            self.watcher_thread.join(timeout=2.0)
        
        # Đóng serial
        self.serial_sender.close()
        
        # Đóng GUI
        self.gui.close()
        
        # Cleanup temp
        if self.cleanup_temp:
            try:
                temp_path = Path(self.temp_dir)
                if temp_path.exists():
                    remaining_files = list(temp_path.glob('*'))
                    if remaining_files:
                        print(f"\n🗑️ Cleaning up {len(remaining_files)} temp files...")
                        for f in remaining_files:
                            try:
                                f.unlink()
                            except:
                                pass
            except Exception as e:
                print(f"⚠️ Temp cleanup error: {e}")
        
        print("\n✅ Stopped.")


def load_config(config_path):
    """Load config từ YAML"""
    if yaml is None:
        raise RuntimeError("PyYAML not installed. Run: pip install pyyaml")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    return cfg


def main():
    parser = argparse.ArgumentParser(description='Angle Detection Monitor with GUI')
    parser.add_argument('--config', '-c', type=str, help='Path to config YAML file')
    parser.add_argument('--folder', type=str, help='Watch folder path')
    parser.add_argument('--csv', type=str, help='CSV config file path')
    parser.add_argument('--com-port', type=str, help='COM port (e.g., COM3)')
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        if not os.path.exists(args.config):
            raise FileNotFoundError(f"Config file not found: {args.config}")
        print(f"📄 Loading config: {args.config}")
        config = load_config(args.config)
    else:
        # Auto-detect config
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_config = os.path.join(script_dir, 'image_monitor_simple_kp_config.yaml')
        
        if os.path.exists(default_config):
            print(f"📄 Loading default config: {default_config}")
            config = load_config(default_config)
        else:
            # Use defaults
            config = {
                'watch_folder': args.folder or 'images/input',
                'csv_file': args.csv or 'keypoint_fc.csv',
                'com_output': {
                    'port': args.com_port,
                    'baudrate': 9600
                },
                'processing': {
                    'models_dir': 'models',
                    'output_dir': 'results',
                    'delete_after_process': False,
                    'instant_copy': True,
                    'temp_dir': 'processing_temp',
                    'cleanup_temp': True
                }
            }
            print("⚠️ No config file found, using defaults")
    
    # Override với CLI arguments
    if args.folder:
        config['watch_folder'] = args.folder
    if args.csv:
        config['csv_file'] = args.csv
    if args.com_port:
        config['com_output']['port'] = args.com_port
    
    # Validate
    if not config.get('csv_file'):
        raise ValueError("CSV file not specified")
    
    if not os.path.exists(config['csv_file']):
        raise FileNotFoundError(f"CSV file not found: {config['csv_file']}")
    
    # Start monitor
    monitor = SimpleAngleMonitor(config)
    monitor.start()


if __name__ == "__main__":
    main()