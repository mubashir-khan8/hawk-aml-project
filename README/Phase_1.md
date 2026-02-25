## Phase 1 — System Setup

This phase establishes the foundation of the entire AML platform.  
The following tasks were completed:

### ✔ Project Structure
A clean, enterprise-grade folder layout was created to organize the system into logical modules:

- `src/` for all backend services  
- `scoring_service/` for the FastAPI microservice  
- `features/`, `models/`, `ingestion/`, `alerting/` for future AML components  
- `dashboard/` for the investigator UI  
- `governance/` for model monitoring and drift reports  
- `docker/` for container configurations  
- `notebooks/` for experiments and analysis  
- `tests/` for unit tests and validation  

### ✔ Python Environment
A virtual environment (`venv`) was created and activated.  
Core dependencies were installed, including:

- FastAPI  
- Uvicorn  
- Kafka clients  
- Scikit-learn  
- PyTorch  
- SHAP  
- Streamlit  
- MLflow  
- EvidentlyAI  

### ✔ Docker Setup
A `docker-compose.yml` file was added to orchestrate:

- FastAPI service  
- Kafka broker  
- PostgreSQL database  

This prepares the system for scalable, production-style deployment.

### ✔ FastAPI Microservice
A minimal scoring service was created with a `/health` endpoint to verify:

- server startup  
- module imports  
- routing  
- environment configuration  

This confirms the microservice architecture is functioning correctly.

### ✔ GitHub Initialization
The project was initialized with Git, committed, and pushed to GitHub for version control and collaboration.