# Base image
FROM python:3.13-slim

# Set the working directory
WORKDIR /app

# Copy our Python script into the image
COPY app.py /app/app.py

# Execute our Python script when the container starts
CMD ["python", "app.py"]