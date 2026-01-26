#!/usr/bin/env python3
"""
FastAPI Backend for IDP Drug Discovery Platform
Main application entry point
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import asyncio
from datetime import datetime
import uuid

app = FastAPI(
    title="IDP Drug Discovery API",
    description="Backend API for protein-ligand docking with real-time progress tracking",
    version="1.0.0"
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js default port
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory storage (replace with database later)
jobs_db = {}
active_connections: dict[str, WebSocket] = {}


# ============================================================================
# Data Models
# ============================================================================

class ProteinInfo(BaseModel):
    """Protein information model"""
    id: str = "alpha_syn_577"
    name: str = "Alpha-Synuclein"
    description: str = "577 conformations from PED00006"
    ensemble_path: str = "data/raw/ped/ensemble"
    conformations: int = 577
    source: str = "PED"


class JobCreateRequest(BaseModel):
    """Request model for creating a docking job"""
    protein_id: str = "alpha_syn_577"
    ligand_smiles: str
    ligand_name: Optional[str] = None
    rl_timesteps: int = 20480
    binding_site_start: int = 61
    binding_site_end: int = 95
    sr_degree: int = 3


class JobStatus(BaseModel):
    """Job status response model"""
    job_id: str
    status: str  # pending, running, completed, failed
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress_percent: int = 0
    current_step: str = "Pending"
    error_message: Optional[str] = None


# ============================================================================
# Endpoints - Protein Management
# ============================================================================

@app.get("/api/proteins/list")
async def list_proteins():
    """List available proteins"""
    proteins = [
        {
            "id": "alpha_syn_577",
            "name": "Alpha-Synuclein",
            "description": "577 conformations from PED00006",
            "ensemble_path": "data/raw/ped/ensemble",
            "conformations": 577,
            "source": "PED",
            "disease": "Parkinson's Disease",
            "residues": 140,
            "recommended": True
        }
    ]
    return {"proteins": proteins}


@app.get("/api/proteins/{protein_id}")
async def get_protein_info(protein_id: str):
    """Get detailed protein information"""
    if protein_id != "alpha_syn_577":
        return JSONResponse(
            status_code=404,
            content={"error": "Protein not found"}
        )
    
    return {
        "id": "alpha_syn_577",
        "name": "Alpha-Synuclein",
        "description": "Intrinsically disordered protein linked to Parkinson's disease",
        "ensemble_info": {
            "conformations": 577,
            "source": "PED00006",
            "ensemble_path": "data/raw/ped/ensemble"
        },
        "properties": {
            "residues": 140,
            "molecular_weight": 14460,
            "isoelectric_point": 4.67,
            "disorder_score": 0.95
        },
        "binding_site": {
            "default_start": 61,
            "default_end": 95,
            "region_name": "NAC region"
        }
    }


# ============================================================================
# Endpoints - Ligand Management
# ============================================================================

@app.get("/api/ligands/library")
async def get_ligand_library():
    """Get preset ligand library"""
    ligands = [
        {
            "name": "Fasudil",
            "smiles": "C1CN(CCN1C2=NC=NC3=C2NC=N3)C(=O)C4=CC=CC=C4",
            "description": "ROCK inhibitor, neuroprotective",
            "category": "therapeutic"
        },
        {
            "name": "Dopamine",
            "smiles": "NCCc1ccc(O)c(O)c1",
            "description": "Neurotransmitter",
            "category": "neurotransmitter"
        },
        {
            "name": "Curcumin",
            "smiles": "COc1cc(\\C=C\\C(=O)CC(=O)\\C=C\\c2ccc(O)c(OC)c2)ccc1O",
            "description": "Natural compound, anti-aggregation",
            "category": "natural"
        }
    ]
    return {"ligands": ligands}


@app.post("/api/ligands/validate")
async def validate_ligand(smiles: str):
    """Validate SMILES string"""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"valid": False, "error": "Invalid SMILES string"}
        
        # Calculate basic properties
        from rdkit.Chem import Descriptors
        return {
            "valid": True,
            "properties": {
                "molecular_weight": Descriptors.MolWt(mol),
                "num_atoms": mol.GetNumAtoms(),
                "num_h_donors": Descriptors.NumHDonors(mol),
                "num_h_acceptors": Descriptors.NumHAcceptors(mol),
                "logp": Descriptors.MolLogP(mol)
            }
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}


# ============================================================================
# Endpoints - Job Management
# ============================================================================

@app.post("/api/jobs/create")
async def create_job(request: JobCreateRequest):
    """Create a new docking job"""
    job_id = str(uuid.uuid4())
    
    # Import Celery task
    from worker import run_docking_pipeline
    
    # Submit to Celery
    task = run_docking_pipeline.apply_async(
        args=[request.dict()],
        task_id=job_id
    )
    
    job = {
        "job_id": job_id,
        "status": "pending",
        "created_at": datetime.now().isoformat(),
        "config": request.dict(),
        "progress_percent": 0,
        "current_step": "Pending",
        "celery_task_id": task.id
    }
    
    jobs_db[job_id] = job
    
    return {
        "job_id": job_id,
        "status": "pending",
        "message": "Job submitted successfully"
    }


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get job status"""
    if job_id not in jobs_db:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
    
    # Get Celery task status
    from worker import celery_app
    from celery.result import AsyncResult
    
    task = AsyncResult(job_id, app=celery_app)
    
    # Update job with Celery state
    job = jobs_db[job_id]
    
    if task.state == 'PENDING':
        job['status'] = 'pending'
    elif task.state == 'STARTED':
        job['status'] = 'running'
    elif task.state == 'PROGRESS':
        job['status'] = 'running'
        if task.info:
            job.update(task.info)
    elif task.state == 'SUCCESS':
        job['status'] = 'completed'
        job['progress_percent'] = 100
        job['results'] = task.result
    elif task.state == 'FAILURE':
        job['status'] = 'failed'
        job['error_message'] = str(task.info)
    
    return job


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel a running job"""
    if job_id not in jobs_db:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
    
    # Revoke Celery task
    from worker import celery_app
    celery_app.control.revoke(job_id, terminate=True)
    
    jobs_db[job_id]["status"] = "cancelled"
    
    return {"message": "Job cancelled successfully"}


# ============================================================================
# WebSocket - Real-time Progress
# ============================================================================

@app.websocket("/ws/jobs/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """WebSocket for real-time job progress updates"""
    await websocket.accept()
    active_connections[job_id] = websocket
    
    from worker import celery_app
    from celery.result import AsyncResult
    
    try:
        while True:
            # Get latest task state from Celery
            task = AsyncResult(job_id, app=celery_app)
            
            progress_data = {
                "job_id": job_id,
                "status": task.state.lower(),
                "timestamp": datetime.now().isoformat()
            }
            
            if task.state == 'PROGRESS' and task.info:
                progress_data.update(task.info)
            elif task.state == 'SUCCESS':
                progress_data['progress_percent'] = 100
                progress_data['current_step'] = 'Completed'
                progress_data['results'] = task.result
                
                # Send final update and close
                await websocket.send_json({
                    "type": "complete",
                    "data": progress_data
                })
                break
            elif task.state == 'FAILURE':
                progress_data['error'] = str(task.info)
                
                # Send error and close
                await websocket.send_json({
                    "type": "error",
                    "data": progress_data
                })
                break
            
            # Send progress update
            await websocket.send_json({
                "type": "progress",
                "data": progress_data
            })
            
            # Wait before next update
            await asyncio.sleep(1)
            
    except WebSocketDisconnect:
        if job_id in active_connections:
            del active_connections[job_id]


# ============================================================================
# Health Check
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "active_jobs": len([j for j in jobs_db.values() if j["status"] == "running"])
    }


@app.get("/")
async def root():
    """Root endpoint with API info"""
    return {
        "name": "IDP Drug Discovery API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": {
            "proteins": "/api/proteins/list",
            "ligands": "/api/ligands/library",
            "jobs": "/api/jobs/create"
        }
    }


# ============================================================================
# Run Server
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
