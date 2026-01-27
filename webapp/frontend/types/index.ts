// Type definitions for the IDP Drug Discovery Platform

export interface JobConfig {
    protein_id: string
    ligand_smiles: string
    ligand_name?: string
    rl_timesteps: number
    binding_site_start: number
    binding_site_end: number
    sr_degree: number
}

export interface JobStatus {
    job_id: string
    status: 'pending' | 'running' | 'completed' | 'failed'
    created_at: string
    progress_percent: number
    current_step: string
    substep?: string
    config: JobConfig
    best_affinity?: number
    conformers_sampled?: number
    r2_score?: number
    equation?: string
    results?: Results
    error_message?: string
}

export interface Results {
    metadata: {
        date: string
        ligand: string
        smiles: string
        n_conformers: number
        n_episodes: number
        rl_timesteps: number
    }
    idp_metrics: {
        mean_rmsf: number
        mean_rg: number
        std_rg: number
    }
    ensemble_sampling: {
        unique_conformers_sampled: number
        total_conformers: number
        coverage_percent: number
    }
    docking_results: {
        best_affinity_kcal_mol: number
        best_position: number[]
        best_conformer: number
        mean_affinity: number
        std_affinity: number
    }
    symbolic_regression: {
        r2_score: number
        degree: number
        features: string[]
        equation: string
        variance_explained_percent: number
    }
}

export interface Ligand {
    name: string
    smiles: string
    description: string
    category: string
}

export interface WebSocketMessage {
    type: 'progress' | 'complete' | 'error'
    data: JobStatus
}
