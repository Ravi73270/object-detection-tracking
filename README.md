# 🎯 Real-Time Object Detection & Tracking

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9-green?style=for-the-badge&logo=opencv)
![SORT](https://img.shields.io/badge/Tracker-SORT-orange?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

> **CodeAlpha Internship — AI Track | Task 4**  
> Real-time multi-object detection and tracking using YOLOv8 + SORT algorithm with OpenCV.

---

## 📌 Overview

This project implements a complete **real-time video pipeline** that:
- 📷 Reads frames from a **webcam** or **video file** using OpenCV
- 🔍 Detects objects using **YOLOv8** (pre-trained on 80 COCO classes)
- 🎯 Tracks every object across frames using **SORT** (Kalman Filter + Hungarian Algorithm)
- 🏷️ Displays each object with a **unique Track ID**, class label, and confidence score
- 💾 Saves annotated output video and screenshots

---

## 🗂️ Folder Structure