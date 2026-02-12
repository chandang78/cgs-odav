FROM python:3.10-slim

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install ultralytics

RUN pip uninstall -y opencv-python
RUN pip install opencv-python-headless

# Copy project files
COPY . .

# Set Python path
ENV PYTHONPATH=/app/src

# Expose Streamlit port
EXPOSE 8501

# Default command
CMD ["bash"]
