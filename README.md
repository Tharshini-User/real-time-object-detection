# AI-Based Traffic Monitoring System

An AI-powered video-based traffic monitoring application that detects, tracks, classifies, and counts vehicles using YOLO, OpenCV, and Python. The system analyzes vehicle movement across a virtual counting line and generates directional traffic statistics through an interactive Streamlit dashboard.

## Project Overview

The AI-Based Traffic Monitoring System is designed to analyze traffic videos and extract useful traffic-flow information.

It uses YOLO for vehicle detection and tracking, OpenCV for video processing and annotation, and Streamlit for interactive traffic analytics and visualization.

The application identifies four vehicle categories:
- Cars
- Trucks
- Buses
- Motorcycles

By tracking vehicle IDs and monitoring their positions relative to a virtual counting line, the system calculates upward and downward vehicle counts and generates traffic analytics.

## Problem Statement

Manual traffic monitoring and vehicle counting can be time-consuming and difficult to perform consistently, particularly when analyzing long traffic videos.

This project aims to automate vehicle detection, tracking, classification, and directional counting through computer vision techniques, providing structured traffic statistics and visual insights.

## Key Features

### 1. Vehicle Detection and Tracking
- Detects vehicles using the YOLO object detection model.
- Tracks detected vehicles across consecutive video frames.
- Identifies vehicles using tracking IDs.
- Supports four vehicle classes: car, truck, bus, and motorcycle.

### 2. Direction-Based Vehicle Counting
- Uses a virtual counting line to identify vehicle crossings.
- Counts upward and downward vehicle movement.
- Uses tracking IDs to avoid counting the same tracked vehicle more than once.
- Calculates class-wise directional vehicle counts.

### 3. Traffic Analytics
- Total vehicle count.
- Upward and downward traffic counts.
- Traffic direction percentages.
- Dominant traffic direction.
- Difference between upward and downward traffic.
- Most frequently counted vehicle.
- Vehicle-type distribution and percentages.

### 4. Vehicle Flow Analysis
- Calculates overall vehicle flow rate.
- Calculates upward and downward flow rates.
- Displays video duration.
- Classifies vehicle volume into configurable flow levels.

**Note:** The flow-level classification currently uses provisional vehicle-volume thresholds. It is not a validated road-congestion measurement.

### 5. Interactive Dashboard

The Streamlit dashboard provides three main sections:

**Traffic Overview**
- Main traffic metrics.
- Direction-wise traffic comparison.
- Vehicle flow-rate analysis.
- Traffic direction percentages.
- Interactive Plotly charts.

**Vehicle Analytics**
- Vehicle-type counts.
- Vehicle distribution bar chart.
- Vehicle percentage chart.
- Interactive vehicle distribution donut chart.
- Vehicle-wise directional analysis.
- Traffic insights summary.

**Processed Video**
- Processed video playback.
- Downloadable annotated MP4 video.
- Downloadable traffic analytics CSV report.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO | Vehicle detection and tracking |
| Ultralytics | YOLO model integration |
| OpenCV | Video processing and annotation |
| Streamlit | Interactive web application |
| Plotly | Interactive data visualization |
| Pandas | Traffic analytics and CSV reports |
| NumPy | Numerical operations |
| FFmpeg | Browser-compatible video conversion |

## System Architecture

```text
             Traffic Video
                   |
                   v
            Video Upload
                   |
                   v
            OpenCV Processing
                   |
                   v
          YOLO Vehicle Detection
                   |
                   v
           Vehicle Tracking
                   |
                   v
          Tracking ID Extraction
                   |
                   v
          Virtual Line Crossing
                   |
             +-----+-----+
             |           |
             v           v
          Upward      Downward
          Counting    Counting
             |           |
             +-----+-----+
                   |
                   v
          Traffic Analytics
                   |
          +--------+--------+
          |                 |
          v                 v
     Data Analysis      Video Annotation
          |                 |
          v                 v
    Streamlit Dashboard  Processed Video
          |                 |
          +--------+--------+
                   |
                   v
           CSV and MP4 Export
```

## Project Structure

```text
real-time-object-detection/
│
├── app.py
├── detector.py
├── video_detector.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── yolo26n.pt
│
├── outputs/
│
├── sample_videos/
│
└── screenshots/
```

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible supported Python version.
- Visual Studio Code or another Python IDE.
- pip package manager.
- Internet connection for installing dependencies and obtaining model weights if necessary.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project directory:

```bash
cd real-time-object-detection
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Set up the YOLO model

The project uses the `yolo26n.pt` model.

The model weights are not committed to this repository. Ensure that the weights are available in the project root or that Ultralytics can download the supported model automatically.

### Step 5: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Open the Streamlit application.
2. Upload a supported traffic video.
3. Preview the uploaded video.
4. Click the **Process Video** button.
5. Allow the system to perform vehicle detection and tracking.
6. Explore the Traffic Overview tab.
7. Review vehicle distribution and directional analytics in Vehicle Analytics.
8. Watch the annotated output in Processed Video.
9. Download the processed MP4 video.
10. Download the traffic analytics CSV report.

## Output and Analytics

The system generates the following outputs:

- Annotated traffic video with detection boxes and analytics overlays.
- Total upward and downward vehicle counts.
- Class-wise vehicle counts.
- Traffic direction percentages.
- Vehicle-type percentages.
- Vehicle flow-rate statistics.
- Interactive charts and traffic insights.
- CSV analytics report.


## Project Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Traffic Overview
![Traffic Overview](screenshots/traffic_overview.png)

### Vehicle Analytics
![Vehicle Analytics](screenshots/vehicle_analytics.png)

### Processed Traffic Video
![Processed Video](screenshots/processed_video.png)


## Current Limitations

- Vehicle counts depend on detection quality and tracking-ID consistency.
- Occlusion and missed detections can affect counting accuracy.
- The virtual counting line has a fixed position that may require adjustment for different camera views.
- Direction labels represent movement relative to the configured counting line, not geographical directions.
- Vehicle flow levels use provisional thresholds and should not be treated as validated congestion classifications.
- The application processes uploaded videos rather than directly connecting to a live CCTV or camera stream.

## Future Enhancements

- Live CCTV and IP camera integration.
- Improved vehicle tracking and counting accuracy.
- Configurable virtual counting line.
- Vehicle speed estimation.
- Road occupancy measurement and calibrated congestion analysis.
- Time-interval-based traffic analysis.
- Traffic trend visualization and historical reporting.
- Database integration for storing traffic analytics.
- Cloud deployment.

## Project Outcome

The project demonstrates the application of computer vision, object detection, object tracking, video analytics, and interactive data visualization to automated traffic monitoring.

It brings together YOLO-based detection, OpenCV video processing, Python analytics, and Streamlit visualization in an integrated application.

## Author

**Tharshini**

B.Tech – Artificial Intelligence and Data Science

**Project:** AI-Based Traffic Monitoring System
