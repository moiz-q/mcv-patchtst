#!/usr/bin/env python3
"""
Setup script for MCV-PatchTST Load Forecasting System
"""

import os
import subprocess
import sys
from pathlib import Path

def run_command(cmd, cwd=None):
    """Run a command and return success status"""
    try:
        result = subprocess.run(cmd, shell=True, cwd=cwd, check=True, 
                              capture_output=True, text=True)
        print(f"✓ {cmd}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {cmd}")
        print(f"Error: {e.stderr}")
        return False

def main():
    print("🚀 Setting up MCV-PatchTST Load Forecasting System...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Install Python dependencies
    print("\n📦 Installing Python dependencies...")
    if not run_command("pip install -r requirements.txt"):
        print("❌ Failed to install Python dependencies")
        sys.exit(1)
    
    # Check if Node.js is available
    print("\n🔍 Checking Node.js...")
    if not run_command("node --version"):
        print("❌ Node.js is required. Please install Node.js 16+ from https://nodejs.org/")
        sys.exit(1)
    
    # Install frontend dependencies
    print("\n📦 Installing frontend dependencies...")
    frontend_path = Path("frontend")
    if not run_command("npm install", cwd=frontend_path):
        print("❌ Failed to install frontend dependencies")
        sys.exit(1)
    
    print("\n✅ Setup complete!")
    print("\n🎯 Next steps:")
    print("1. Start the backend server:")
    print("   cd backend && python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000")
    print("\n2. Start the frontend (in a new terminal):")
    print("   cd frontend && npm run dev")
    print("\n3. Open your browser to http://localhost:5173")
    print("\n📚 See README.md for detailed usage instructions")

if __name__ == "__main__":
    main()