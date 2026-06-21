import sys,os
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QHBoxLayout, QMessageBox, QFileDialog,QInputDialog
from PyQt5.QtGui import QImage, QPixmap,QIcon
import cv2
from ultralytics import YOLO
# 固定Qt + OpenCV冲突，服务器无界面运行（必加！）

# 核心：无界面模式
os.environ["QT_QPA_PLATFORM"] = "offscreen"
# 消除XDG_RUNTIME_DIR警告
os.environ["XDG_RUNTIME_DIR"] = "/tmp/runtime-root"
# 屏蔽Qt所有无关警告
os.environ["QT_LOGGING_RULES"] = "*.warning=false"
# 禁用OpenCV自带Qt冲突
os.environ["OPENCV_QT_PLUGINS"] = ""

class Worker:
    def __init__(self):
        self.model = None
        self.cap = None
        self.current_annotated_image = None
        self.temp_video_path = "temp_video.mp4"  # 临时文件路径
        self.video_writer = None  # 用于缓存检测后的视频
        self.detection_type = None

    def init_video_writer(self, frame_size, fps=30):
        print(1)
        if self.video_writer is not None:
            self.video_writer.release()
        self.video_writer = cv2.VideoWriter(self.temp_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)

    def load_model(self):
        model_path, _ = QFileDialog.getOpenFileName(None, "选择模型文件", "", "模型文件 (*.pt)")
        if model_path:
            self.model = YOLO(model_path)
            if self.model:
                return True
            else:
                return False

    def load_video(self):
        video_path, _ = QFileDialog.getOpenFileName(None, "选择视频文件", "", "视频文件 (*.mp4 *.avi)")
        if video_path:
            self.cap = cv2.VideoCapture(video_path)
            if not self.cap.isOpened():
                QMessageBox.critical(None, "错误", "无法打开视频文件！")
                self.cap = None
            else:
                frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(self.cap.get(cv2.CAP_PROP_FPS))
                self.init_video_writer((frame_width, frame_height), fps)
                return True
        return False

    def process_frame(self):
        if self.cap is not None:
            success, frame = self.cap.read()
            if success:
                results = self.model.predict(source=frame)
                return results
        return None

    def detect_objects(self, frame):
        det_info = []
        class_ids = frame[0].boxes.cls
        class_names_dict = frame[0].names
        for class_id in class_ids:
            class_name = class_names_dict[int(class_id)]
            det_info.append(class_name)
        return det_info

    def save_image(self,image):
        if image is not None:
            file_name, _ = QFileDialog.getSaveFileName(None, "保存图片", "", "JPEG (*.jpg);;PNG (*.png);;All Files (*)")
            if file_name:
                cv2.imwrite(file_name,image)

    def save_video_frame(self, frame):
        if self.video_writer is not None:
            self.video_writer.write(frame)

    def clear_temp_video(self):
        # 删除临时文件
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.temp_video_path and os.path.exists(self.temp_video_path):
            os.remove(self.temp_video_path)
            self.temp_video_path = "temp_video.mp4"

    def save_temp_video(self):
        save_path, _ = QFileDialog.getSaveFileName(None, "保存检测视频", "", "视频文件 (*.mp4)")
        if save_path and os.path.exists(self.temp_video_path):
            os.rename(self.temp_video_path, save_path)  # 保存文件到指定位置

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("基于YOLOv11的GIS设备泄漏检测")
        #self.setWindowIcon(QIcon("icon.png"))
        self.setGeometry(300, 150, 1200, 600)

        # 创建两个 QLabel 分别显示左右图像
        self.label1 = QLabel()
        self.label1.setAlignment(Qt.AlignCenter)
        self.label1.setMinimumSize(580, 450)  # 设置大小
        self.label1.setStyleSheet('border:3px solid #6950a1; background-color: black;')  # 添加边框并设置背景颜色为黑色

        self.label2 = QLabel()
        self.label2.setAlignment(Qt.AlignCenter)
        self.label2.setMinimumSize(580, 450)  # 设置大小
        self.label2.setStyleSheet('border:3px solid #6950a1; background-color: black;')  # 添加边框并设置背景颜色为黑色

        # 水平布局，用于放置左右两个 QLabel
        layout = QVBoxLayout()
        hbox_video = QHBoxLayout()
        hbox_video.addWidget(self.label1)
        hbox_video.addWidget(self.label2)
        layout.addLayout(hbox_video)

        self.worker = Worker()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(1000 // 30)  # 30帧

        # 创建按钮布局
        hbox_buttons = QHBoxLayout()
        # 添加模型选择按钮
        self.load_model_button = QPushButton("👆模型选择")
        self.load_model_button.clicked.connect(self.load_model)
        self.load_model_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.load_model_button)

        # 添加图片检测按钮
        self.image_detect_button = QPushButton("🖼️️图片检测")
        self.image_detect_button.clicked.connect(self.select_image)
        self.image_detect_button.setEnabled(False)
        self.image_detect_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.image_detect_button)

        # 添加图片文件夹检测按钮
        self.folder_detect_button = QPushButton("️📁文件夹检测")
        self.folder_detect_button.clicked.connect(self.detect_folder)
        self.folder_detect_button.setEnabled(False)
        self.folder_detect_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.folder_detect_button)

        # 添加视频检测按钮
        self.video_detect_button = QPushButton("🎬视频检测")
        self.video_detect_button.clicked.connect(self.load_video)
        self.video_detect_button.setEnabled(False)
        self.video_detect_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.video_detect_button)

        # 添加摄像头检测按钮
        self.camera_detect_button = QPushButton("🎥摄像头检测")
        self.camera_detect_button.clicked.connect(self.detect_camera)
        self.camera_detect_button.setEnabled(False)
        self.camera_detect_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.camera_detect_button)

        # 添加显示检测物体按钮
        self.display_objects_button = QPushButton("🔍显示检测物体")
        self.display_objects_button.clicked.connect(self.show_detected_objects)
        self.display_objects_button.setEnabled(False)
        self.display_objects_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.display_objects_button)

        # # 添加保存检测结果按钮
        self.save_button = QPushButton("💾保存检测结果")
        self.save_button.clicked.connect(self.save_detection)
        self.save_button.setEnabled(False)
        self.save_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.save_button)

        # 添加退出按钮
        self.exit_button = QPushButton("❌退出")
        self.exit_button.clicked.connect(self.exit_application)
        self.exit_button.setFixedSize(120, 30)
        hbox_buttons.addWidget(self.exit_button)

        layout.addLayout(hbox_buttons)
        central_widget = QWidget()
        central_widget.setLayout(layout)
        self.setCentralWidget(central_widget)

    def save_detection(self):
        detection_type = self.worker.detection_type
        if detection_type == "image":
            self.save_detection_results()
        elif detection_type == "video":
            self.save_detection_video()

    def select_image(self):
        if self.worker.cap:
            self.worker.cap.release()
            self.current_results = None
            self.timer.stop()
            self.label1.clear()
            self.label2.clear()
        image_path, _ = QFileDialog.getOpenFileName(None, "选择图片文件", "", "图片文件 (*.jpg *.jpeg *.png)")
        self.flag = 0
        self.detect_image(image_path)

    def detect_folder(self):
        if self.worker.cap:
            self.worker.cap.release()
            self.current_results = None
            self.timer.stop()
        self.label1.clear()
        self.label2.clear()
        folder_path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        self.flag = 1
        if folder_path:
            image_paths = []
            for filename in os.listdir(folder_path):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    image_path = os.path.join(folder_path, filename)
                    image_paths.append(image_path)
            for image_path in image_paths:
                self.detect_image(image_path)

    def detect_image(self,image_path):
        if image_path:
            print(image_path)
            image = cv2.imread(image_path)
            if image is not None:
                if self.flag == 0:
                    results = self.worker.model.predict(image)
                elif self.flag == 1:
                    results = self.worker.model.predict(image_path, save=True)
                self.worker.detection_type = "image"
                if results:
                    self.current_results = results
                    self.worker.current_annotated_image = results[0].plot()
                    annotated_image = self.worker.current_annotated_image
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    height1, width1, channel1 = image_rgb.shape
                    bytesPerLine1 = 3 * width1
                    qimage1 = QImage(image_rgb.data, width1, height1, bytesPerLine1, QImage.Format_RGB888)
                    pixmap1 = QPixmap.fromImage(qimage1)
                    self.label1.setPixmap(pixmap1.scaled(self.label1.size(), Qt.KeepAspectRatio))
                    annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
                    height2, width2, channel2 = annotated_image.shape
                    bytesPerLine2 = 3 * width2
                    qimage2 = QImage(annotated_image.data, width2, height2, bytesPerLine2, QImage.Format_RGB888)
                    pixmap2 = QPixmap.fromImage(qimage2)
                    self.label2.setPixmap(pixmap2.scaled(self.label2.size(), Qt.KeepAspectRatio))
                    self.save_button.setEnabled(True)
            cv2.waitKey(300) # 修改图片切换时间
    def check_cloud_camera(self, ip):
        cap = cv2.VideoCapture(ip)
        if cap.isOpened():
            cap.release()
            return True
        return False

    def detect_local_cameras(self):
        available_cameras = []
        for index in range(5):
            cap = cv2.VideoCapture(index)
            if cap.isOpened():
                available_cameras.append(str(index))
                cap.release()
        return available_cameras
    def select_camera(self):
        self.camera_path = None
        camera_type, ok = QInputDialog.getItem(self, '选择摄像头', '请选择摄像头类型:', ['本机摄像头', '云摄像头'], 0, False)
        if ok:
            if camera_type == '本机摄像头':
                self.camera_type = 'local'
                available_cameras = self.detect_local_cameras()
                if available_cameras:
                    camera_id, ok = QInputDialog.getItem(self, '选择本机摄像头', '请选择可用的摄像头:', available_cameras, 0, False)
                    if ok:
                        self.camera_path = int(camera_id)
                        self.worker.clear_temp_video()
                        QMessageBox.information(self, '提示', f'已选择本机摄像头: {camera_id}')
                    else:
                        self.camera_path = None
                else:
                    QMessageBox.warning(self, '错误', '未检测到可用的本机摄像头')
                    self.camera_path = None
            elif camera_type == '云摄像头':
                self.camera_type = 'cloud'
                camera_ip, ok = QInputDialog.getText(self, '输入云摄像头IP', '请输入云摄像头IP地址:')
                if ok:
                    if self.check_cloud_camera(camera_ip):
                        self.camera_ip = camera_ip
                        self.camera_path = camera_ip
                        self.worker.clear_temp_video()
                        QMessageBox.information(self, '提示', f'已连接到云摄像头: {camera_ip}')
                    else:
                        QMessageBox.warning(self, '错误', '无法连接到云摄像头，请检查IP地址是否正确')
                        self.camera_path = None
                else:
                    self.camera_path = None
        else:
            self.camera_path = None

    def detect_camera(self):
        if self.worker.cap:
            self.worker.cap.release()
            self.worker.clear_temp_video()
        self.select_camera()
        if self.camera_path == None:
            return
        if self.camera_type == 'local':
            self.worker.cap = cv2.VideoCapture(self.camera_path)
        elif self.camera_type == 'cloud':
            self.worker.cap = cv2.VideoCapture(self.camera_path)
        if not self.worker.cap.isOpened():
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("错误")
            msg_box.setText("无法连接到摄像头！")
            msg_box.exec_()
            self.worker.cap = None
            return
        print(123)
        frame_width = int(self.worker.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        print(frame_width)
        frame_height = int(self.worker.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(frame_height)
        fps = int(self.worker.cap.get(cv2.CAP_PROP_FPS))
        print(fps)
        self.worker.init_video_writer((frame_width, frame_height), fps)
        print(4)
        while self.worker.cap.isOpened():
            self.save_button.setEnabled(True)
            self.worker.detection_type = "video"
            ret, frame = self.worker.cap.read()
            if ret:
                results = self.worker.model.predict(frame)
                if results:
                    annotated_frame = results[0].plot()
                    height1, width1, channel1 = frame.shape
                    bytesPerLine1 = 3 * width1
                    qimage1 = QImage(frame.data, width1, height1, bytesPerLine1, QImage.Format_BGR888)
                    pixmap1 = QPixmap.fromImage(qimage1)
                    self.label1.setPixmap(pixmap1.scaled(self.label1.size(), Qt.KeepAspectRatio))
                    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    height2, width2, channel2 = annotated_frame.shape
                    bytesPerLine2 = channel2 * width2
                    qimage2 = QImage(annotated_frame.data, width2, height2, bytesPerLine2, QImage.Format_RGB888)
                    pixmap2 = QPixmap.fromImage(qimage2)
                    self.label2.setPixmap(pixmap2.scaled(self.label2.size(), Qt.KeepAspectRatio))
                cv2.waitKey(1)  # 保持图像刷新
            else:
                break
        if self.worker.cap:
            self.worker.cap.release()
        if self.worker.video_writer:
            self.worker.video_writer.release()
            self.worker.video_writer = None

    def save_detection_results(self):
        self.worker.clear_temp_video()
        if self.worker.current_annotated_image is not None:
            self.worker.save_image(self.worker.current_annotated_image)

    def load_video(self):
        self.current_results = None
        if self.worker.model is not None and self.worker.load_video():
            self.display_objects_button.setEnabled(True)
            self.save_button.setEnabled(True)
            self.worker.detection_type = "video"
            self.timer.start(1000 // 30)  # 重新启动视频帧更新
    def update_frame(self):
        frame = self.worker.process_frame()
        if frame:
            original_frame = frame[0].orig_img
            annotated_frame = frame[0].plot()
            self.worker.save_video_frame(annotated_frame)  # 保存每一帧到缓存
            # 显示原始图像在 label1
            original_frame = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
            height1, width1, channel1 = original_frame.shape
            bytesPerLine1 = 3 * width1
            qimage1 = QImage(original_frame.data, width1, height1, bytesPerLine1, QImage.Format_RGB888)
            pixmap1 = QPixmap.fromImage(qimage1)
            self.label1.setPixmap(pixmap1.scaled(self.label1.size(), Qt.KeepAspectRatio))
            # 显示检测后的图像在 label2
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            height2, width2, channel2 = annotated_frame.shape
            bytesPerLine2 = 3 * width2
            qimage2 = QImage(annotated_frame.data, width2, height2, bytesPerLine2, QImage.Format_RGB888)
            pixmap2 = QPixmap.fromImage(qimage2)
            self.label2.setPixmap(pixmap2.scaled(self.label2.size(), Qt.KeepAspectRatio))

    def show_detected_objects(self):
        frame = self.worker.process_frame() if self.worker.cap else self.current_results
        if frame:
            det_info = self.worker.detect_objects(frame)
            if det_info:
                object_count = len(det_info)
                object_info = f"识别到的物体总个数：{object_count}\n"
                object_dict = {}
                for obj in det_info:
                    if obj in object_dict:
                        object_dict[obj] += 1
                    else:
                        object_dict[obj] = 1
                sorted_objects = sorted(object_dict.items(), key=lambda x: x[1], reverse=True)
                for obj_name, obj_count in sorted_objects:
                    object_info += f"{obj_name}: {obj_count}\n"
                self.show_message_box("识别结果", object_info)
            else:
                self.show_message_box("识别结果", "未检测到物体")

    def save_detection_video(self):
        self.timer.stop()
        if self.worker.video_writer:
            self.worker.video_writer.release()
            self.worker.video_writer = None
        self.worker.save_temp_video()
        if self.worker.cap and self.worker.cap.isOpened():
            frame_width = int(self.worker.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(self.worker.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(self.worker.cap.get(cv2.CAP_PROP_FPS))
            self.worker.init_video_writer((frame_width, frame_height), fps)
        self.timer.start(1000 // 30)

    def show_message_box(self, title, message):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.exec_()
    def load_model(self):
        if self.worker.load_model():
            self.image_detect_button.setEnabled(True)
            self.folder_detect_button.setEnabled(True)
            self.video_detect_button.setEnabled(True)
            self.camera_detect_button.setEnabled(True)
            self.display_objects_button.setEnabled(True)
    def exit_application(self):
        if self.worker.cap:
            self.worker.cap.release()
        self.worker.clear_temp_video()
        sys.exit()

    def closeEvent(self, event):
        # 关闭应用时清除缓存
        self.worker.clear_temp_video()
        self.worker.cap.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
