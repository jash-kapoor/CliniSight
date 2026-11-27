#!/usr/bin/env bash
# CliniSight: One-time Oracle Cloud VM setup script
# Run this ONCE after SSH-ing into your new VM:
#   chmod +x deploy/setup-oracle-vm.sh && ./deploy/setup-oracle-vm.sh
#
# This script:
#   1. Updates the system
#   2. Installs Docker and Docker Compose
#   3. Opens port 8000 in the OS firewall (iptables)
#   4. Clones the repo
#   5. Prompts you for secrets and creates server/.env
#   6. Builds and starts the backend

set -euo pipefail

echo "=== CliniSight Oracle Cloud VM Setup ==="
echo ""

# 1. System update
echo "[1/6] Updating system packages..."
sudo apt-get update -y && sudo apt-get upgrade -y

# 2. Install Docker
echo "[2/6] Installing Docker..."
if ! command -v docker &> /dev/null; then
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker "$USER"
    echo "    Docker installed. You may need to log out and back in for group changes."
else
    echo "    Docker already installed."
fi

# Install Docker Compose plugin if not present
if ! docker compose version &> /dev/null 2>&1; then
    echo "    Installing Docker Compose plugin..."
    sudo apt-get install -y docker-compose-plugin
else
    echo "    Docker Compose already installed."
fi

# 3. Open port 8000 in OS firewall (Oracle Linux / Ubuntu)
echo "[3/6] Opening port 8000 in OS firewall..."
if command -v iptables &> /dev/null; then
    sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 8000 -j ACCEPT
    # Persist iptables rules
    if command -v netfilter-persistent &> /dev/null; then
        sudo netfilter-persistent save
    elif [ -f /etc/iptables/rules.v4 ]; then
        sudo sh -c "iptables-save > /etc/iptables/rules.v4"
    fi
    echo "    Port 8000 opened in iptables."
else
    echo "    iptables not found. You may need to open port 8000 manually."
fi

# 4. Clone the repository
echo "[4/6] Cloning CliniSight repository..."
REPO_DIR="$HOME/CliniSight"
if [ -d "$REPO_DIR" ]; then
    echo "    Repository already exists at $REPO_DIR. Pulling latest..."
    cd "$REPO_DIR" && git pull
else
    git clone https://github.com/jash-kapoor/CliniSight.git "$REPO_DIR"
    cd "$REPO_DIR"
fi

# 5. Create server/.env with secrets
echo "[5/6] Configuring environment..."
ENV_FILE="$REPO_DIR/server/.env"
if [ -f "$ENV_FILE" ]; then
    echo "    server/.env already exists. Skipping creation."
    echo "    Edit it manually if you need to change values: nano $ENV_FILE"
else
    echo ""
    echo "    You need two secrets:"
    echo "    - GOOGLE_API_KEY: Get from https://aistudio.google.com/apikey"
    echo "    - API_SHARED_SECRET: A random token to secure backend-frontend communication"
    echo ""

    read -rp "    Enter your GOOGLE_API_KEY: " GOOGLE_KEY
    # Generate a random shared secret
    SHARED_SECRET=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))" 2>/dev/null || openssl rand -base64 32)
    echo "    Generated API_SHARED_SECRET: $SHARED_SECRET"
    echo "    (Save this -- you will need it for Streamlit Cloud secrets too)"

    cat > "$ENV_FILE" <<EOF
GOOGLE_API_KEY=${GOOGLE_KEY}
GEMINI_CHAT_MODEL=gemini-3.1-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
VECTOR_STORE=chroma
LOCAL_VECTORSTORE_DIR=/app/local_vectorstore
MAX_UPLOAD_SIZE_MB=25
REPORT_TTL_HOURS=24
ALLOWED_ORIGINS=http://localhost:8501,http://127.0.0.1:8501
API_SHARED_SECRET=${SHARED_SECRET}
DEMO_MODE=false
RATE_LIMIT_UPLOADS_PER_HOUR=10
RATE_LIMIT_QUESTIONS_PER_HOUR=60
ENABLE_OCR_CROSSCHECK=true
HOST=0.0.0.0
PORT=8000
EOF
    echo "    server/.env created."
fi

# 6. Build and start
echo "[6/6] Building and starting CliniSight backend..."
cd "$REPO_DIR"
docker compose up -d --build

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Backend is running at: http://$(curl -s ifconfig.me 2>/dev/null || echo '<your-vm-public-ip>'):8000"
echo "Health check: http://$(curl -s ifconfig.me 2>/dev/null || echo '<your-vm-public-ip>'):8000/health"
echo ""
echo "Next steps:"
echo "  1. Add an Ingress Rule in Oracle Cloud Console for port 8000 (see deployment guide)"
echo "  2. Deploy the Streamlit frontend on Streamlit Community Cloud"
echo "  3. Set BACKEND_URL and API_SHARED_SECRET in Streamlit secrets"
echo ""
echo "Useful commands:"
echo "  docker compose logs -f          # View live logs"
echo "  docker compose restart           # Restart the backend"
echo "  docker compose down              # Stop the backend"
echo "  docker compose up -d --build     # Rebuild after code changes"
echo "  docker volume ls                 # List persistent volumes"
