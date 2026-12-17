# 🚗 Breakdown Car Assistant
### AI-Powered Vehicle Fault Detection and Repair Guidance System

## 1. Project Overview

Breakdown Car Assistant is an AI-powered web application designed to help vehicle owners understand possible vehicle problems, identify dashboard warning lights, monitor simulated sensor readings, and find nearby mechanics.

The system integrates Artificial Intelligence, Machine Learning, Data Science, Computer Vision, sensor simulation, OBD diagnostics, and a local AI chatbot into one Flask-based web application.

The project provides preliminary fault guidance and helps users understand when professional mechanical assistance may be required.

## 2. Project Objectives

- Predict possible vehicle faults based on reported symptoms.
- Identify dashboard warning lights using Computer Vision.
- Monitor simulated vehicle sensor readings.
- Retrieve information about OBD diagnostic trouble codes.
- Analyse vehicle complaint data and generate forecasts.
- Help users locate nearby mechanics.
- Provide conversational vehicle repair guidance through a local AI chatbot.
- Integrate all modules into a single web application.

## 3. Project Team and Module Responsibilities

### Member 1 – AI/ML Module

**Objective:** Predict possible vehicle faults based on user-reported symptoms.

**Implementation:**
- Developed a symptom-based vehicle fault prediction system.
- Used TF-IDF vectorisation and cosine similarity.
- Integrated an automotive fault dataset.
- Integrated an SQLite-based OBD diagnostic trouble code database.
- Implemented symptom prediction and OBD lookup functions.
- Developed simulated vehicle sensor monitoring.

**Key features:**
- Symptom-based fault prediction.
- Possible fault ranking with similarity scores.
- OBD code lookup.
- Sensor analysis and warning generation.

**Important files:**
- `aiml_module.py`
- `cleaned_car_faults.csv`
- `automotive_faults (AIML fault prediction).json`
- `dtc-database/data/dtc_codes.db`
- `sensor_simulator.py`

### Member 2 – Data Science and Analytics

**Objective:** Analyse vehicle complaint data to identify trends and generate forecasts.

**Implementation:**
- Processed and cleaned the vehicle complaint dataset.
- Analysed yearly vehicle complaint trends.
- Examined component-related complaints.
- Analysed crash and fire-related complaint patterns.
- Compared manufacturer safety-related complaint information.
- Developed forecasting models for future complaint trends.
- Evaluated forecasting performance using error metrics.

**Dataset details:**
- 418,804 cleaned records.
- 17 columns.
- Complaint data covering 2020–2024.

**Key results:**

| Metric | Result |
|---|---:|
| MAE | 495.154 |
| RMSE | 647.363 |
| MAPE | 5.908% |
| Baseline MAE | 663 |

**Important files include:**
- `cleaned_vehicle_complaints.csv`
- `year_wise_analysis.csv`
- `advanced_component_analysis.csv`
- `manufacturer_safety_comparison.csv`
- `future_complaint_predictions.csv`
- `prediction_model_metrics.csv`

### Member 3 – Computer Vision Module

**Objective:** Identify vehicle dashboard warning lights using image recognition.

**Implementation:**
- Prepared an expanded dashboard warning-light image dataset.
- Developed a YOLOv8-based object detection model.
- Trained and tested the model using CPU execution.
- Integrated image scanning into the Flask web application.
- Implemented warning-light detection and annotated image output.

**Dataset details:**

| Category | Images |
|---|---:|
| Training | 3,946 |
| Validation | 674 |
| Testing | 667 |
| Total | 5,287 |

**Model:** YOLOv8n

**Key features:**
- Dashboard image upload.
- Warning-light detection.
- Detection confidence scores.
- Annotated image output.

**Important files include:**
- `dataset/expanded_warning_lights/`
- `runs/detect/warning_light_final/weights/best.pt`
- `data.yaml`

### Member 4 – Web Application and Integration

**Objective:** Integrate all project modules into a user-friendly web application.

**Technology:** Python Flask

**Implementation:**
- Developed the central Flask application.
- Integrated AI/ML fault prediction.
- Integrated sensor monitoring and OBD diagnostics.
- Integrated Computer Vision image scanning.
- Connected Data Science analytics and reports.
- Implemented nearby mechanic search.
- Developed the AI Repair Chatbot using Ollama.

**Key features:**
- Dashboard.
- Fault prediction.
- OBD diagnostics.
- Sensor monitoring.
- Image scanning.
- Analytics and reports.
- Nearby mechanic finder.
- AI Repair Chatbot.

## 4. AI Repair Chatbot – Ollama Integration

The project includes a locally running AI chatbot powered by Ollama.

**Model:** `llama3.2:3b`

The chatbot uses information supplied by the project's existing modules to provide relevant vehicle guidance.

**Capabilities:**
- Explains possible AI/ML fault predictions.
- Provides guidance about relevant sensor alerts.
- Explains OBD diagnostic information.
- Uses relevant Computer Vision scan results.
- Provides basic vehicle self-check guidance.
- Explains when professional mechanical assistance is necessary.
- Maintains relevant conversational context.
- Directs users to the Nearby Mechanics page when required.

The chatbot runs locally through the Ollama API, avoiding the need for a cloud-based LLM service for its responses.

**Safety:** Chatbot responses are informational and do not replace professional vehicle inspection or diagnosis.

## 5. Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Flask |
| Machine Learning | Scikit-learn |
| Text Processing | TF-IDF |
| Similarity Matching | Cosine Similarity |
| Computer Vision | YOLOv8, OpenCV |
| Data Analysis | Pandas, NumPy |
| Data Visualisation | Matplotlib |
| Database | SQLite |
| Local AI | Ollama, Llama 3.2 |
| Mechanic Search | OpenStreetMap Overpass API |
| Maps and Navigation | Google Maps |

## 6. Project Folder Structure

```text
breakdown car analysis/
│
├── AI ML model/
│   ├── aiml_module.py
│   ├── cleaned_car_faults.csv
│   ├── automotive_faults (AIML fault prediction).json
│   ├── sensor_simulator.py
│   └── dtc-database/
│       └── data/
│           └── dtc_codes.db
│
├── Data Science/
│   ├── cleaned_vehicle_complaints.csv
│   ├── year_wise_analysis.csv
│   ├── advanced_component_analysis.csv
│   ├── manufacturer_safety_comparison.csv
│   ├── future_complaint_predictions.csv
│   └── prediction_model_metrics.csv
│
├── Computer Vision/
│   ├── dataset/
│   │   └── expanded_warning_lights/
│   └── runs/
│       └── detect/
│           └── warning_light_final/
│               └── weights/
│                   └── best.pt
│
└── Web Application/
    ├── app.py
    ├── ollama_service.py
    ├── templates/
    ├── static/
    └── requirements.txt
```

*Note: This is a representative structure. Additional project files, templates, datasets and generated outputs are maintained in their respective folders.*

## 7. Installation and Execution

### Prerequisites

- Python 3.12 or compatible version.
- Ollama installed.
- Required Python packages.
- Project datasets and model files.

### Step 1 – Install Python Dependencies

Open PowerShell in the Web Application directory:

```powershell
pip install -r requirements.txt
```

If a dependency is not included in the requirements file, install the required package separately.

### Step 2 – Start Ollama

Ensure Ollama is running and the model is available:

```powershell
ollama list
```

The required model is:

```powershell
ollama pull llama3.2:3b
```

### Step 3 – Run the Flask Application

```powershell
cd "Web Application"
python app.py
```

### Step 4 – Open the Application

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

The dashboard provides access to the integrated project modules.

## 8. System Workflow

1. The user opens the Breakdown Car Assistant web application.
2. The user enters vehicle symptoms or provides a dashboard image.
3. The AI/ML module predicts possible faults.
4. The Computer Vision module identifies dashboard warning lights when an image is submitted.
5. The sensor simulator generates vehicle sensor readings.
6. The OBD module retrieves diagnostic code information.
7. The Data Science module provides complaint analytics and forecasts.
8. The AI Repair Chatbot explains relevant available results.
9. If professional assistance is required, the user can access the Nearby Mechanics page.

## 9. Safety and Limitations

- AI/ML predictions indicate possible faults, not confirmed diagnoses.
- Computer Vision detections may not always be accurate.
- Sensor readings are simulated rather than collected from physical vehicle hardware.
- OBD information depends on the available diagnostic database.
- Data Science forecasts are estimates based on historical data.
- Mechanic availability and locations depend on external map and location services.
- The chatbot provides informational guidance and cannot physically inspect a vehicle.

## 10. Future Enhancements

- Integration with real vehicle OBD hardware.
- Improved fault prediction using larger datasets.
- Further improvement of dashboard warning-light detection.
- Additional vehicle manufacturer-specific diagnostic support.
- Enhanced chatbot responses and multilingual support.
- Improved real-time vehicle monitoring.

## 11. Conclusion

Breakdown Car Assistant combines multiple AI and software technologies to provide an integrated vehicle assistance platform.

By bringing together fault prediction, Computer Vision, sensor simulation, OBD diagnostics, vehicle complaint analytics, mechanic navigation and a locally powered AI chatbot, the project aims to make preliminary vehicle troubleshooting more accessible and understandable.

The system demonstrates how different Artificial Intelligence and Data Science modules can work together through a central web application.

---

**Project:** Breakdown Car Assistant  
**Architecture:** Integrated multi-module Flask web application  
**AI Assistant:** Ollama – Llama 3.2 3B
#   B r e a k d o w n - C a r - A s s i s t a n t  
 