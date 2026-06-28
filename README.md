Real-Time Person Detection and Re-Identification System

This project is a computer vision-based real-time person detection, tracking, and re-identification system developed using YOLOv8, OpenCV, and BoT-SORT tracking. The system is designed to detect multiple people in a video, track their movement continuously, and preserve their identity even if they leave the frame and reappear later.

The model first uses YOLOv8 for accurate human detection and then applies BoT-SORT for multi-object tracking. To improve identity consistency, the system uses a custom Re-Identification (ReID) logic based on spatial distance matching. This allows the model to reconnect a person’s identity when the tracker assigns a new ID after temporary disappearance.

Additionally, the project supports custom dataset training, enabling users to train YOLOv8 on their own data for improved performance in specific environments. After training, the system evaluates the model using performance metrics such as mAP (mean Average Precision) and IoU (Intersection over Union).

Key Features: 
Real-time person detection in video streams,
Multi-person tracking with persistent IDs,
Person re-identification after reappearance,
Custom YOLOv8 training support,
Performance evaluation (IoU, mAP50, mAP50-95),
Automatic fixed-name assignment for detected persons,
Distance-based matching for identity recovery

Use Cases
Smart surveillance systems,
Security monitoring,
Attendance management,
Crowd analysis,
Human movement tracking,
Public safety applications,

Tech Stack
Python
OpenCV
YOLOv8 (Ultralytics)
BoT-SORT Tracker
