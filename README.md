# 🚗 Breakdown Car Assistant

## AI-Powered Vehicle Fault Detection and Assistance System

### 1. Project Overview

Breakdown Car Assistant is an AI-powered web application designed to help vehicle owners identify vehicle problems, understand possible faults, and find nearby mechanics.

The system integrates Artificial Intelligence, Machine Learning, Data Science, Computer Vision, and Web Development to provide an intelligent vehicle assistance platform.

It analyzes vehicle symptoms, simulated sensor readings, dashboard warning lights, and vehicle complaint data to assist users in understanding potential vehicle problems.

### 2. Project Objectives

- Identify possible vehicle faults using Machine Learning.
- Analyze vehicle symptoms and provide fault predictions.
- Simulate real-time vehicle sensor readings.
- Detect dashboard warning lights using Computer Vision.
- Analyze historical vehicle complaint data.
- Provide an AI-powered repair chatbot.
- Help users locate nearby mechanics.
- Present vehicle information through an interactive web application.

### 3. Project Modules

The project consists of four major modules developed by four team members.

#### Member 1 – AI/ML Model

**Technologies:** Python, Scikit-learn, TF-IDF, Cosine Similarity, SQLite.

Responsibilities:
- Develop a vehicle fault prediction system.
- Analyze user-reported vehicle symptoms.
- Identify possible faulty vehicle components.
- Use TF-IDF vectorization and cosine similarity for symptom matching.
- Integrate an OBD Diagnostic Trouble Code (DTC) database.
- Analyze simulated vehicle sensor readings.
- Generate possible fault predictions with confidence scores.

#### Member 2 – Data Science and Analytics

**Technologies:** Python, Pandas, NumPy, Matplotlib, Scikit-learn.

Responsibilities:
- Process and clean historical vehicle complaint data.
- Perform exploratory data analysis.
- Identify common vehicle complaint categories.
- Analyze complaint trends over different years.
- Study crash and fire-related complaint patterns.
- Develop time-series forecasting for future vehicle complaints.
- Evaluate forecasting performance using MAE, RMSE, and MAPE.
- Generate analytical insights and visualizations.

#### Member 3 – Computer Vision

**Technologies:** Python, OpenCV, YOLOv8, Ultralytics.

Responsibilities:
- Develop a dashboard warning light detection system.
- Prepare and process the warning light image dataset.
- Train a YOLOv8 object detection model.
- Detect and classify different dashboard warning indicators.
- Display detected warning lights and confidence scores.
- Integrate the trained model with the web application.

#### Member 4 – Web Application and Integration

**Technologies:** Python, Flask, HTML, CSS, JavaScript, Ollama, Google Maps.

Responsibilities:
- Develop the Flask-based web application.
- Integrate the AI/ML fault prediction module.
- Integrate the Computer Vision detection module.
- Connect the Data Science analytics module.
- Develop the AI Repair Chatbot.
- Display vehicle sensor information and fault reports.
- Implement nearby mechanic search.
- Integrate map-based mechanic navigation.
- Develop an interactive dashboard.

### 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | Scikit-learn |
| Computer Vision | OpenCV, YOLOv8 |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Database | SQLite |
| AI Chatbot | Ollama |
| Frontend | HTML, CSS, JavaScript |
| Mapping | Google Maps |
| Version Control | Git, GitHub |

### 5. System Architecture

The application follows a modular architecture in which four independent modules are integrated through a Flask-based web application.

**System Workflow:**

1. The user enters vehicle symptoms or uploads a dashboard image.
2. The AI/ML module analyzes symptoms and predicts possible faults.
3. The Computer Vision module detects dashboard warning lights.
4. The sensor simulator generates vehicle sensor readings.
5. The Data Science module provides historical complaint insights.
6. The AI Repair Chatbot helps users understand the predicted faults.
7. The mechanic navigation module helps users find nearby repair services.
8. Results are displayed through the web dashboard.

### 6. Project Directory Structure

```text
Breakdown-Car-Assistant/
│
├── AI ML model/
│   ├── aiml_module.py
│   ├── cleaned_car_faults.csv
│   ├── automotive_faults (AIML fault prediction).json
│   └── dtc-database/
│
├── Computer Vision/
│   ├── dataset/
│   ├── unseen_test_images/
│   ├── runs/
│   │   └── detect/
│   │       └── warning_light_final/
│   │           └── weights/
│   │               └── best.pt
│   ├── data.yaml
│   └── other model files
│
├── Data Science/
│   ├── cleaned_vehicle_complaints.csv
│   ├── analysis and forecasting files
│   └── visualizations/
│
├── Web Application/
│   ├── app.py
│   ├── aiml_module.py
│   ├── sensor_simulator.py
│   ├── ollama_service.py
│   ├── templates/
│   └── static/
│
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

*Note: The directory structure is a representative overview. The actual repository may contain additional files and folders.*

### 7. Installation and Setup

#### Prerequisites

- Python 3.10 or above
- Git
- Git LFS
- Ollama (for local chatbot functionality)

#### Step 1: Clone the Repository

```bash
git clone https://github.com/TanushriJK-0906/Breakdown-Car-Assistant.git
```

#### Step 2: Navigate to the Project

```bash
cd Breakdown-Car-Assistant
```

#### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

#### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

#### Step 5: Download Git LFS Files

```bash
git lfs install
git lfs pull
```

#### Step 6: Start Ollama

Install Ollama and download the required model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running.

#### Step 7: Run the Web Application

```bash
cd "Web Application"
python app.py
```

Open the local application in your browser using the Flask URL displayed in the terminal, typically:

```text
http://127.0.0.1:5000
```

### 8. Key Features

**1. AI-Based Vehicle Fault Prediction**

Analyzes vehicle symptoms and predicts possible faulty components.

**2. Vehicle Sensor Simulation**

Generates simulated readings for parameters such as:
- Engine temperature
- Battery voltage
- Engine RPM
- Engine load

**3. Dashboard Warning Light Detection**

Uses YOLOv8 to identify and classify dashboard warning indicators from uploaded images.

**4. Vehicle Complaint Analytics**

Analyzes historical vehicle complaint data and identifies trends and patterns.

**5. AI Repair Chatbot**

Provides conversational assistance to help users understand vehicle faults and possible repair steps.

**6. Nearby Mechanic Navigation**

Helps users find nearby mechanics and access navigation through map services.

### 9. Expected Results

The integrated application aims to provide:

- Possible vehicle fault predictions based on symptoms.
- Dashboard warning light detection results.
- Simulated sensor readings.
- Historical vehicle complaint analysis.
- AI-based repair assistance.
- Nearby mechanic information and navigation.

The system is intended as a preliminary vehicle troubleshooting assistant. Predictions should be verified by a qualified mechanic before repairs are performed.

### 10. Future Enhancements

- Integration with real vehicle OBD-II hardware.
- Support for additional vehicle models.
- Improved fault prediction accuracy.
- Expansion of the dashboard warning light dataset.
- Integration with remotely hosted AI services.
- Mobile application development.
- Improved real-time vehicle monitoring.
- Additional diagnostic and maintenance recommendations.

### 11. Limitations

- Sensor readings are simulated and are not collected directly from a physical vehicle.
- Fault predictions are based on available training data and symptom matching.
- Computer Vision performance depends on image quality and trained model coverage.
- AI chatbot availability depends on the configured AI service.
- Mechanic availability and location accuracy depend on external map and location services.

### 12. Conclusion

Breakdown Car Assistant demonstrates how Artificial Intelligence, Machine Learning, Computer Vision, and Data Science can be integrated into a single vehicle assistance platform.

By combining fault prediction, dashboard warning light detection, vehicle complaint analytics, sensor simulation, chatbot assistance, and mechanic navigation, the project aims to make preliminary vehicle troubleshooting easier and more accessible.

The project also demonstrates modular software development, model integration, data processing, and full-stack web application development.

---

**Project:** Breakdown Car Assistant  
**Repository:** https://github.com/TanushriJK-0906/Breakdown-Car-Assistant  
**Domain:** Artificial Intelligence and Machine Learning  
**Development:** Academic Capstone Project
