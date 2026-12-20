# Base image
# Base image
FROM python:3.13-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory
WORKDIR /app

# Copy dependency configuration
COPY pyproject.toml .

# Install dependencies
RUN uv sync

# Copy our Python script into the image
COPY app.py /app/app.py

# Execute our Python application
CMD ["uv", "run", "python", "app.py"]