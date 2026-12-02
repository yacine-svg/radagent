# Hugging Face Space (Docker SDK) for RadAgent. The Space holds only this file and README.md:
# the code comes from GitHub, the model weights from the GitHub Release (downloaded by ml/vision.py).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user

# Branch to deploy. "Factory rebuild" in the Space settings pulls the latest commit.
ARG BRANCH=a2-indiana-model
RUN git clone --depth 1 --branch ${BRANCH} https://github.com/yacine-svg/radagent.git app
WORKDIR /home/user/app

RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt

# Download the weights and build the synthetic patient DB at build time (faster first visit)
RUN python -c "import ml.vision" && python -c "from data.make_patients import build; build()"

ENV RADAGENT_MCP=inprocess
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
