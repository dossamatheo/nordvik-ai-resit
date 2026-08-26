# Nordvik Outdoor - AI Operational Solutions (RESIT Examination)

This repository contains the complete technical implementation for the individual RESIT examination (Module BARBM222 — AI Product Management and Design). The project provides two local, open-source AI solutions for Nordvik Outdoor: a fine-tuned computer vision model for warehouse quality assurance (Part A) and a local RAG support assistant (Part B).

---

## 📁 Repository Structure & File Descriptions

* **`app.py`** : The Streamlit graphical user interface for Part A (Quality Assurance / Defect Detection).
* **`api.py`** : The backend logic and routing supporting the Part A inspection workflow.
* **`train_model.py`** : The local PyTorch training script used to fine-tune the ResNet18 model on synthetic hardgoods defect data.
* **`generate_data.py`** : The script used to generate the synthetic carabiner dataset (`carabiner_dataset`).
* **`defect_model.pth`** : The saved model weights resulting from the local fine-tuning process.
* **`rag_app.py`** : The standalone Streamlit application running the local RAG pipeline (Llama 3.2, ChromaDB, LangChain) for customer support (Part B).
* **`nordvik_docs/`** : Folder containing internal company text files (`garantie_nordvik.txt`, `normes_security.txt`) acting as the knowledge base for the RAG system.
* **`requirements.txt`** : Complete list of Python package dependencies required to run the environment.

---

## ⚙️ Setup and Reproducibility Instructions

To run this project locally on your machine, follow these steps:

### 1. Clone the Repository & Setup Virtual Environment
```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
python -m venv venv
# On Windows:
venv\Scripts\activate
2. Install Dependencies
Bash
pip install -r requirements.txt
3. Ensure Ollama is Running (Required for Part B)
Make sure Ollama is installed and running on your system, with the required models pulled:

Bash
ollama pull llama3.2
ollama pull nomic-embed-text
4. Run the Applications
To launch the Quality Assurance GUI (Part A):

Bash
streamlit run app.py
To launch the RAG Support Assistant (Part B):

Bash
streamlit run rag_app.py
