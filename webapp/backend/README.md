# Backend API for IDP Drug Discovery Platform

## Quick Start

### 1. Setup
```bash
./setup.sh
```

### 2. Start API Server
```bash
uvicorn main:app --reload --port 8000
```

### 3. Start Worker (in another terminal)
```bash
./start_worker.sh
```

### 4. Test
```bash
curl -X POST http://localhost:8000/api/jobs/create \
  -H "Content-Type: application/json" \
  -d '{"ligand_smiles":"NCCc1ccc(O)c(O)c1","ligand_name":"Dopamine"}'
```

## API Documentation

Once running, visit: http://localhost:8000/docs

## Files

- `main.py` - FastAPI application
- `worker.py` - Celery worker for pipeline execution
- `requirements.txt` - Python dependencies
- `setup.sh` - Redis setup
- `start_worker.sh` - Worker startup
