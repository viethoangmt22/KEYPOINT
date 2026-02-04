#!/usr/bin/env python3
"""
image_monitor_simple_kp_with_gui.py - Angle Monitor with GUI Display (ROI Only Version)
Chỉ hiển thị các ROI đã được crop và xử lý, không hiển thị ảnh gốc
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
    """Quản lý hiển thị GUI với OpenCV - Chỉ hiển thị ROI"""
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
        
    def draw_roi_result(self, roi_img, roi_info):
        """Vẽ kết quả lên ROI đã crop - với tọa độ tương đối trong ROI"""
        result_img = roi_img.copy()
        
        roi_id = roi_info['roi_id']
        result = roi_info['result']
        roi_bbox = roi_info['roi_bbox']  # [x1, y1, x2, y2] trong ảnh gốc
        
        # Offset để convert từ tọa độ ảnh gốc sang tọa độ ROI
        offset_x = roi_bbox[0]
        offset_y = roi_bbox[1]
        
        # Màu theo kết quả
        color = self.color_ok if result == "OK" else self.color_ng
        
        # Vẽ border cho ROI
        h, w = result_img.shape[:2]
        cv2.rectangle(result_img, (0, 0), (w-1, h-1), color, 3)
        
        # Vẽ ROI ID ở góc trên
        cv2.putText(result_img, roi_id, 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, color, 2)
        
        # Vẽ keypoints và góc nếu có
        detections = roi_info.get('detections', [])
        for det in detections:
            # Vẽ bbox detection (convert sang tọa độ ROI)
            det_bbox = det.get('bbox')
            if det_bbox:
                dx1 = det_bbox[0] - offset_x
                dy1 = det_bbox[1] - offset_y
                dx2 = det_bbox[2] - offset_x
                dy2 = det_bbox[3] - offset_y
                cv2.rectangle(result_img, (dx1, dy1), (dx2, dy2), (200, 200, 100), 2)
            
            # Vẽ keypoints (convert sang tọa độ ROI)
            kps = det.get('keypoints', [])
            if len(kps) > 0:
                # Vẽ tất cả keypoints
                for i, (kx, ky) in enumerate(kps):
                    # Convert sang tọa độ ROI
                    roi_kx = int(kx - offset_x)
                    roi_ky = int(ky - offset_y)
                    
                    cv2.circle(result_img, (roi_kx, roi_ky), 5, self.color_kp, -1)
                    cv2.putText(result_img, str(i), 
                               (roi_kx+8, roi_ky-8), 
                               cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, self.color_kp, 2)
                
                # Vẽ đường nối giữa 2 keypoints được sử dụng
                kp_idx_1 = det.get('keypoint_idx_1')
                kp_idx_2 = det.get('keypoint_idx_2')
                
                if kp_idx_1 is not None and kp_idx_2 is not None:
                    if kp_idx_1 < len(kps) and kp_idx_2 < len(kps):
                        kp1 = kps[kp_idx_1]
                        kp2 = kps[kp_idx_2]
                        
                        # Convert sang tọa độ ROI
                        roi_kp1 = (int(kp1[0] - offset_x), int(kp1[1] - offset_y))
                        roi_kp2 = (int(kp2[0] - offset_x), int(kp2[1] - offset_y))
                        
                        # Vẽ đường nối với mũi tên (từ kp1 → kp2)
                        cv2.arrowedLine(result_img, roi_kp1, roi_kp2,
                                       self.color_line, 3, tipLength=0.3)
                        
                        # Vẽ góc
                        angle = det.get('angle')
                        if angle is not None:
                            # Vẽ góc ở giữa 2 keypoints
                            mid_x = int((roi_kp1[0] + roi_kp2[0]) / 2)
                            mid_y = int((roi_kp1[1] + roi_kp2[1]) / 2)
                            
                            angle_text = f"{angle:.1f}"
                            cv2.putText(result_img, angle_text,
                                       (mid_x, mid_y-15),
                                       cv2.FONT_HERSHEY_SIMPLEX,
                                       0.8, self.color_line, 2)
        
        return result_img
    
    def create_composite_display(self, image, roi_results, final_result, filename=""):
        """Tạo composite display với tất cả ROI được sắp xếp"""
        
        if not roi_results:
            # Không có ROI, tạo ảnh placeholder
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "No ROI detected", 
                       (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.0, (255, 255, 255), 2)
            roi_images = [placeholder]
        else:
            # Crop và vẽ từng ROI
            roi_images = []
            for roi_info in roi_results:
                roi_bbox = roi_info['roi_bbox']
                x1, y1, x2, y2 = roi_bbox
                
                # Crop ROI từ ảnh gốc
                roi_img = image[y1:y2, x1:x2].copy()
                
                # Vẽ kết quả lên ROI
                roi_with_result = self.draw_roi_result(roi_img, roi_info)
                roi_images.append(roi_with_result)
        
        # Sắp xếp các ROI thành lưới
        composite = self._arrange_rois_in_grid(roi_images)
        
        return composite
    
    def _arrange_rois_in_grid(self, roi_images):
        """Sắp xếp các ROI thành lưới"""
        n_rois = len(roi_images)
        
        if n_rois == 0:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Tính số hàng và cột
        if n_rois <= 2:
            rows, cols = 1, n_rois
        elif n_rois <= 4:
            rows, cols = 2, 2
        elif n_rois <= 6:
            rows, cols = 2, 3
        else:
            rows = int(np.ceil(np.sqrt(n_rois)))
            cols = int(np.ceil(n_rois / rows))
        
        # Tìm kích thước tối đa của ROI
        max_h = max(img.shape[0] for img in roi_images)
        max_w = max(img.shape[1] for img in roi_images)
        
        # Padding giữa các ROI
        padding = 10
        
        # Tính kích thước canvas
        canvas_h = rows * max_h + (rows - 1) * padding
        canvas_w = cols * max_w + (cols - 1) * padding
        
        # Tạo canvas
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        
        # Đặt từng ROI lên canvas
        for idx, roi_img in enumerate(roi_images):
            row = idx // cols
            col = idx % cols
            
            y_start = row * (max_h + padding)
            x_start = col * (max_w + padding)
            
            h, w = roi_img.shape[:2]
            
            # Đặt ROI vào giữa ô
            y_offset = (max_h - h) // 2
            x_offset = (max_w - w) // 2
            
            y_pos = y_start + y_offset
            x_pos = x_start + x_offset
            
            canvas[y_pos:y_pos+h, x_pos:x_pos+w] = roi_img
        
        return canvas
    
    def update(self, image, roi_results, final_result, filename=""):
        """Cập nhật hiển thị với kết quả mới"""
        with self.lock:
            # Tạo composite display (chỉ ROI)
            display_img = self.create_composite_display(image, roi_results, final_result, filename)
            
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
    
    def show(self, wait_time=1):
        """Hiển thị frame hiện tại và xử lý phím bấm"""
        with self.lock:
            if self.current_image is not None:
                cv2.imshow(self.window_name, self.current_image)
        
        # Xử lý phím bấm
        key = cv2.waitKey(wait_time) & 0xFF
        
        if key == ord('q'):
            return 'quit'
        elif key == ord(' '):  # Space
            self.paused = not self.paused
            state = "PAUSED" if self.paused else "RESUMED"
            print(f"\n{'⏸️' if self.paused else '▶️'} {state}")
            return 'pause' if self.paused else 'resume'
        elif key == ord('r'):
            self.reset_stats()
            print("\n🔄 Stats reset")
            return 'reset'
        
        return None
    
    def reset_stats(self):
        """Reset thống kê"""
        with self.lock:
            self.total_ok = 0
            self.total_ng = 0
            self.total_processed = 0
            self.history.clear()
    
    def close(self):
        """Đóng cửa sổ"""
        cv2.destroyAllWindows()
        self.is_running = False
        print("✅ GUI closed")


class SerialSender:
    """Gửi kết quả qua COM port"""
    def __init__(self, com_config):
        self.enabled = False
        self.port = None
        self.ser = None
        
        if serial is None:
            print("⚠️ pyserial not installed, COM output disabled")
            return
        
        if not com_config or not com_config.get('port'):
            print("ℹ️ No COM port configured, serial output disabled")
            return
        
        try:
            port = com_config['port']
            baudrate = com_config.get('baudrate', 9600)
            
            self.ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=1
            )
            self.port = port
            self.enabled = True
            print(f"✅ Serial port opened: {port} @ {baudrate}")
        except Exception as e:
            print(f"⚠️ Cannot open serial port: {e}")
    
    def send(self, result):
        """Gửi OK/NG qua serial"""
        if not self.enabled or not self.ser:
            return
        
        try:
            message = f"{result}\n"
            self.ser.write(message.encode())
            print(f"   📡 Sent to {self.port}: {result}")
        except Exception as e:
            print(f"   ⚠️ Serial send error: {e}")
    
    def close(self):
        """Đóng serial port"""
        if self.ser:
            try:
                self.ser.close()
                print(f"✅ Serial port closed: {self.port}")
            except:
                pass


class MultiROIDetector:
    """Detector cho nhiều ROI với keypoint angle check"""
    def __init__(self, csv_file, models_dir='models'):
        self.csv_file = csv_file
        self.models_dir = Path(models_dir)
        
        # Load ROI config từ CSV
        self.roi_configs = self._load_roi_config()
        
        # Load models
        self.models = self._load_models()
        
        print(f"\n{'='*60}")
        print(f"✅ Loaded {len(self.roi_configs)} ROI configurations")
        print(f"✅ Loaded {len(self.models)} YOLO models")
        print(f"{'='*60}\n")
    
    def _load_roi_config(self):
        """Load ROI config từ CSV"""
        df = pd.read_csv(self.csv_file)
        
        configs = []
        for _, row in df.iterrows():
            # Hỗ trợ cả 2 format: (x_min,y_min,x_max,y_max) hoặc (roi_x1,roi_y1,roi_x2,roi_y2)
            if 'x_min' in df.columns:
                roi_bbox = [
                    int(row['x_min']),
                    int(row['y_min']),
                    int(row['x_max']),
                    int(row['y_max'])
                ]
            else:
                roi_bbox = [
                    int(row['roi_x1']),
                    int(row['roi_y1']),
                    int(row['roi_x2']),
                    int(row['roi_y2'])
                ]
            
            config = {
                'roi_id': row['roi_id'],
                'roi_bbox': roi_bbox,
                'model_name': row['model_name'],
                'expected_angle': float(row['expected_angle']),
                'angle_tolerance': float(row['angle_tolerance']),
                'keypoint_idx_1': int(row['keypoint_idx_1']),
                'keypoint_idx_2': int(row['keypoint_idx_2'])
            }
            configs.append(config)
            
            print(f"  ROI: {config['roi_id']}")
            print(f"    - bbox: {config['roi_bbox']}")
            print(f"    - model: {config['model_name']}")
            print(f"    - angle: {config['expected_angle']}° ± {config['angle_tolerance']}°")
            print(f"    - keypoints: [{config['keypoint_idx_1']}, {config['keypoint_idx_2']}]")
        
        return configs
    
    def _load_models(self):
        """Load tất cả models được sử dụng"""
        if YOLO is None:
            raise RuntimeError("ultralytics not installed. Run: pip install ultralytics")
        
        model_names = set(cfg['model_name'] for cfg in self.roi_configs)
        models = {}
        
        for model_name in model_names:
            # Tự động thêm .pt nếu chưa có extension
            if not model_name.endswith('.pt'):
                model_file = model_name + '.pt'
            else:
                model_file = model_name
            
            model_path = self.models_dir / model_file
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            model = YOLO(str(model_path))
            models[model_name] = model
            print(f"  ✅ Loaded: {model_file}")
        
        return models
    
    def detect(self, image):
        """
        Phát hiện trên tất cả ROI
        Returns: (final_result, roi_results)
        """
        roi_results = []
        all_ok = True
        
        for roi_config in self.roi_configs:
            roi_result = self._detect_single_roi(image, roi_config)
            roi_results.append(roi_result)
            
            if roi_result['result'] != "OK":
                all_ok = False
        
        final_result = "OK" if all_ok else "NG"
        
        return final_result, roi_results
    
    def _detect_single_roi(self, image, roi_config):
        """Phát hiện trên một ROI"""
        roi_id = roi_config['roi_id']
        roi_bbox = roi_config['roi_bbox']
        model_name = roi_config['model_name']
        expected_angle = roi_config['expected_angle']
        angle_tolerance = roi_config['angle_tolerance']
        kp_idx_1 = roi_config['keypoint_idx_1']
        kp_idx_2 = roi_config['keypoint_idx_2']
        
        # Crop ROI
        x1, y1, x2, y2 = roi_bbox
        roi_img = image[y1:y2, x1:x2]
        
        # Predict
        model = self.models[model_name]
        results = model.predict(roi_img, verbose=False)
        
        # Parse results
        detections = []
        roi_ok = False  # Mặc định là NG (chưa phát hiện được gì)
        
        if len(results) > 0 and results[0].keypoints is not None:
            kps_data = results[0].keypoints.data.cpu().numpy()
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            # Nếu có detection, kiểm tra góc
            if len(boxes) > 0:
                roi_ok = True  # Tạm thời OK, sẽ kiểm tra góc
                
                for i, (box, kp_array) in enumerate(zip(boxes, kps_data)):
                    # bbox trong tọa độ ảnh gốc
                    det_bbox = [
                        int(box[0]) + x1,
                        int(box[1]) + y1,
                        int(box[2]) + x1,
                        int(box[3]) + y1
                    ]
                    
                    # keypoints trong tọa độ ảnh gốc
                    keypoints = []
                    for kp in kp_array:
                        kx = kp[0] + x1
                        ky = kp[1] + y1
                        keypoints.append((kx, ky))
                    
                    # Tính góc nếu có đủ keypoints
                    angle = None
                    angle_check_result = "N/A"
                    
                    if kp_idx_1 < len(keypoints) and kp_idx_2 < len(keypoints):
                        kp1 = keypoints[kp_idx_1]
                        kp2 = keypoints[kp_idx_2]
                        
                        dx = kp2[0] - kp1[0]
                        dy = kp2[1] - kp1[1]
                        angle = math.degrees(math.atan2(dy, dx))
                        
                        # Normalize về [0, 360]
                        if angle < 0:
                            angle += 360
                        
                        # Check angle
                        angle_diff = abs(angle - expected_angle)
                        if angle_diff > 180:
                            angle_diff = 360 - angle_diff
                        
                        if angle_diff <= angle_tolerance:
                            angle_check_result = "OK"
                        else:
                            angle_check_result = "NG"
                            roi_ok = False  # Góc sai → NG
                    else:
                        # Không đủ keypoints → NG
                        roi_ok = False
                    
                    detections.append({
                        'bbox': det_bbox,
                        'keypoints': keypoints,
                        'keypoint_idx_1': kp_idx_1,
                        'keypoint_idx_2': kp_idx_2,
                        'angle': angle,
                        'expected_angle': expected_angle,
                        'angle_tolerance': angle_tolerance,
                        'angle_check_result': angle_check_result
                    })
        
        result = "OK" if roi_ok else "NG"
        
        return {
            'roi_id': roi_id,
            'roi_bbox': roi_bbox,
            'result': result,
            'detections': detections
        }


class ImageWatcher:
    """Theo dõi folder và đưa ảnh vào queue"""
    def __init__(self, watch_folder, image_queue, poll_interval=0.5,
                 instant_copy=True, temp_dir='processing_temp'):
        self.watch_folder = Path(watch_folder)
        self.image_queue = image_queue
        self.poll_interval = poll_interval
        self.instant_copy = instant_copy
        self.temp_dir = Path(temp_dir)
        self.processed_files = set()
        self.running = False
        
        # Tạo temp dir nếu cần
        if self.instant_copy:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Tạo watch folder nếu chưa có
        self.watch_folder.mkdir(parents=True, exist_ok=True)
        
        print(f"👁️  Instant copy: {self.instant_copy}")
        if self.instant_copy:
            print(f"📁 Temp directory: {self.temp_dir}")
    
    def start(self):
        """Bắt đầu watching"""
        self.running = True
        
        # Quét và đánh dấu tất cả ảnh hiện có để bỏ qua
        existing_files = list(self.watch_folder.glob('*.jpg')) + \
                        list(self.watch_folder.glob('*.png')) + \
                        list(self.watch_folder.glob('*.bmp'))
        
        for img_path in existing_files:
            self.processed_files.add(img_path.name)
        
        if existing_files:
            print(f"ℹ️  Ignored {len(existing_files)} existing image(s) in watch folder")
    
    def stop(self):
        """Dừng watching"""
        self.running = False
    
    def run(self):
        """Vòng lặp chính của watcher"""
        print(f"\n👁️  Watching: {self.watch_folder}")
        
        while self.running:
            try:
                # Tìm ảnh mới
                image_files = list(self.watch_folder.glob('*.jpg')) + \
                             list(self.watch_folder.glob('*.png')) + \
                             list(self.watch_folder.glob('*.bmp'))
                
                for img_path in image_files:
                    if img_path.name in self.processed_files:
                        continue
                    
                    # Đánh dấu đã xử lý
                    self.processed_files.add(img_path.name)
                    
                    if self.instant_copy:
                        # Copy sang temp
                        temp_path = self.temp_dir / img_path.name
                        try:
                            shutil.copy2(img_path, temp_path)
                            print(f"\n📸 New image: {img_path.name}")
                            
                            # Đưa vào queue
                            self.image_queue.put({
                                'path': str(temp_path),
                                'original_path': str(img_path),
                                'filename': img_path.name,
                                'is_temp': True
                            })
                        except Exception as e:
                            print(f"   ⚠️ Copy error: {e}")
                            self.processed_files.remove(img_path.name)
                    else:
                        # Xử lý trực tiếp
                        print(f"\n📸 New image: {img_path.name}")
                        self.image_queue.put({
                            'path': str(img_path),
                            'original_path': str(img_path),
                            'filename': img_path.name,
                            'is_temp': False
                        })
                
                time.sleep(self.poll_interval)
            
            except Exception as e:
                print(f"⚠️ Watcher error: {e}")
                traceback.print_exc()
                time.sleep(1)


class SimpleAngleMonitor:
    """Monitor chính"""
    def __init__(self, config):
        # Config
        watch_folder = config['watch_folder']
        csv_file = config['csv_file']
        com_config = config.get('com_output', {})
        processing_config = config.get('processing', {})
        
        # Components
        self.detector = MultiROIDetector(
            csv_file=csv_file,
            models_dir=processing_config.get('models_dir', 'models')
        )
        
        self.gui = GUIDisplay()
        
        self.serial_sender = SerialSender(com_config)
        
        self.image_queue = queue.Queue()
        
        # Watcher config
        poll_interval = processing_config.get('poll_interval', 0.5)
        instant_copy = processing_config.get('instant_copy', True)
        temp_dir = processing_config.get('temp_dir', 'processing_temp')
        self.cleanup_temp = processing_config.get('cleanup_temp', True)
        self.temp_dir = temp_dir
        
        self.watcher = ImageWatcher(
            watch_folder=watch_folder,
            image_queue=self.image_queue,
            poll_interval=poll_interval,
            instant_copy=instant_copy,
            temp_dir=temp_dir
        )
        
        self.running = False
        self.watcher_thread = None
        
        # Output
        self.output_dir = Path(processing_config.get('output_dir', 'results'))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.delete_after_process = processing_config.get('delete_after_process', False)
        
        print(f"\n📁 Watch folder: {watch_folder}")
        print(f"📁 Output folder: {self.output_dir}")
        print(f"⏱️  Poll interval: {poll_interval}s")
    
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
            
            # Hiển thị GUI (chỉ ROI)
            self.gui.update(image, roi_results, final_result, filename)
            
            # Gửi COM
            self.serial_sender.send(final_result)
            
            # Lưu kết quả - Lưu composite display (chỉ ROI)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"{timestamp}_{final_result}_{filename}"
            output_path = self.output_dir / output_filename
            
            # Tạo composite display để lưu (giống với GUI)
            save_img = self.gui.create_composite_display(image, roi_results, final_result, filename)
            cv2.imwrite(str(output_path), save_img)
            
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
        print("🚀 STARTING ANGLE DETECTION MONITOR (ROI ONLY VIEW)")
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
    parser = argparse.ArgumentParser(description='Angle Detection Monitor with GUI (ROI Only)')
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