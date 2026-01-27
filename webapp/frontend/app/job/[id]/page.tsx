'use client'

import { useState, useEffect, use } from 'react'
import { useRouter } from 'next/navigation'
import { ArrowLeft, Loader2, CheckCircle2, XCircle, Activity, Beaker, TrendingUp } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Progress } from '@/components/ui/progress'
import { api } from '@/lib/api'
import { connectToJob } from '@/lib/websocket'
import { JobStatus } from '@/types'

export default function JobPage({ params }: { params: Promise<{ id: string }> }) {
    const router = useRouter()
    const { id } = use(params)  // Next.js 15: unwrap Promise
    const [jobStatus, setJobStatus] = useState<JobStatus | null>(null)
    const [isConnected, setIsConnected] = useState(false)

    useEffect(() => {
        // Initial fetch
        api.getJobStatus(id).then(setJobStatus).catch(console.error)

        // Connect to WebSocket for real-time updates
        const ws = connectToJob(
            id,
            (message) => {
                setIsConnected(true)
                if (message.data) {
                    setJobStatus(message.data)
                }
            },
            () => {
                setIsConnected(false)
            }
        )

        return () => {
            ws.close()
        }
    }, [id])

    if (!jobStatus) {
        return (
            <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 flex items-center justify-center">
                <Loader2 className="w-12 h-12 text-blue-600 animate-spin" />
            </div>
        )
    }

    const isCompleted = jobStatus.status === 'completed'
    const isFailed = jobStatus.status === 'failed'
    const isRunning = jobStatus.status === 'running'

    return (
        <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
            <div className="container mx-auto px-4 py-8">
                <div className="max-w-5xl mx-auto">
                    {/* Header */}
                    <div className="mb-6">
                        <Button variant="ghost" onClick={() => router.push('/')} className="mb-4">
                            <ArrowLeft className="w-4 h-4 mr-2" />
                            Back to Home
                        </Button>

                        <div className="flex items-center justify-between">
                            <div>
                                <h1 className="text-3xl font-bold text-gray-900">
                                    Job {id.substring(0, 8)}
                                </h1>
                                <p className="text-sm text-gray-600 mt-1">
                                    {jobStatus.config.ligand_name} • {jobStatus.config.rl_timesteps.toLocaleString()} timesteps
                                </p>
                            </div>

                            <div className="flex items-center gap-2">
                                {isCompleted && (
                                    <div className="flex items-center px-4 py-2 bg-green-100 text-green-800 rounded-full">
                                        <CheckCircle2 className="w-5 h-5 mr-2" />
                                        <span className="font-semibold">Completed</span>
                                    </div>
                                )}
                                {isFailed && (
                                    <div className="flex items-center px-4 py-2 bg-red-100 text-red-800 rounded-full">
                                        <XCircle className="w-5 h-5 mr-2" />
                                        <span className="font-semibold">Failed</span>
                                    </div>
                                )}
                                {isRunning && (
                                    <div className="flex items-center px-4 py-2 bg-blue-100 text-blue-800 rounded-full">
                                        <Activity className="w-5 h-5 mr-2 animate-pulse" />
                                        <span className="font-semibold">Running</span>
                                    </div>
                                )}
                            </div>
                        </div>
                    </div>

                    {/* Progress Section */}
                    {!isCompleted && !isFailed && (
                        <Card className="mb-6">
                            <CardHeader>
                                <CardTitle className="flex items-center justify-between">
                                    <span>Progress</span>
                                    <span className="text-2xl font-bold text-blue-600">
                                        {jobStatus.progress_percent}%
                                    </span>
                                </CardTitle>
                            </CardHeader>
                            <CardContent className="space-y-4">
                                <Progress value={jobStatus.progress_percent} className="h-3" />

                                <div className="grid grid-cols-1 gap-4">
                                    <div className="p-4 bg-gray-50 rounded-lg">
                                        <div className="text-sm text-gray-600">Current Step</div>
                                        <div className="text-lg font-semibold text-gray-900 mt-1">
                                            {jobStatus.current_step}
                                        </div>
                                        {jobStatus.substep && (
                                            <div className="text-sm text-gray-600 mt-1">
                                                {jobStatus.substep}
                                            </div>
                                        )}
                                    </div>
                                </div>

                                {/* Live Metrics */}
                                {(jobStatus.best_affinity || jobStatus.conformers_sampled || jobStatus.r2_score) && (
                                    <div className="grid grid-cols-3 gap-4 mt-4">
                                        {jobStatus.conformers_sampled && (
                                            <div className="p-4 bg-white rounded-lg border border-gray-200">
                                                <div className="text-xs text-gray-600 uppercase tracking-wide">Conformers</div>
                                                <div className="text-2xl font-bold text-gray-900 mt-1">
                                                    {jobStatus.conformers_sampled}
                                                </div>
                                                <div className="text-xs text-gray-500">/577</div>
                                            </div>
                                        )}

                                        {jobStatus.best_affinity && (
                                            <div className="p-4 bg-white rounded-lg border border-gray-200">
                                                <div className="text-xs text-gray-600 uppercase tracking-wide">Best Affinity</div>
                                                <div className="text-2xl font-bold text-gray-900 mt-1">
                                                    {jobStatus.best_affinity.toFixed(2)}
                                                </div>
                                                <div className="text-xs text-gray-500">kcal/mol</div>
                                            </div>
                                        )}

                                        {jobStatus.r2_score && (
                                            <div className="p-4 bg-white rounded-lg border border-gray-200">
                                                <div className="text-xs text-gray-600 uppercase tracking-wide">R² Score</div>
                                                <div className="text-2xl font-bold text-gray-900 mt-1">
                                                    {jobStatus.r2_score.toFixed(4)}
                                                </div>
                                                <div className="text-xs text-gray-500">{(jobStatus.r2_score * 100).toFixed(1)}%</div>
                                            </div>
                                        )}
                                    </div>
                                )}

                                {/* Connection Status */}
                                <div className="flex items-center justify-between pt-4 border-t border-gray-200">
                                    <div className="flex items-center text-sm text-gray-600">
                                        <div className={`w-2 h-2 rounded-full mr-2 ${isConnected ? 'bg-green-500' : 'bg-red-500'}`} />
                                        {isConnected ? 'Live updates active' : 'Reconnecting...'}
                                    </div>
                                    <div className="text-xs text-gray-500">
                                        Started: {new Date(jobStatus.created_at).toLocaleString()}
                                    </div>
                                </div>
                            </CardContent>
                        </Card>
                    )}

                    {/* Results Section */}
                    {isCompleted && jobStatus.results && (
                        <div className="space-y-6">
                            {/* Key Metrics */}
                            <Card>
                                <CardHeader>
                                    <CardTitle className="flex items-center">
                                        <Beaker className="w-6 h-6 mr-2 text-blue-600" />
                                        Docking Results
                                    </CardTitle>
                                </CardHeader>
                                <CardContent>
                                    <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
                                        <div>
                                            <div className="text-sm text-gray-600 mb-1">Best Affinity</div>
                                            <div className="text-3xl font-bold text-blue-600">
                                                {jobStatus.results.docking_results.best_affinity_kcal_mol.toFixed(2)}
                                            </div>
                                            <div className="text-xs text-gray-500">kcal/mol</div>
                                        </div>

                                        <div>
                                            <div className="text-sm text-gray-600 mb-1">Best Conformer</div>
                                            <div className="text-3xl font-bold text-gray-900">
                                                {jobStatus.results.docking_results.best_conformer}
                                            </div>
                                            <div className="text-xs text-gray-500">/577</div>
                                        </div>

                                        <div>
                                            <div className="text-sm text-gray-600 mb-1">Mean Affinity</div>
                                            <div className="text-3xl font-bold text-gray-900">
                                                {jobStatus.results.docking_results.mean_affinity.toFixed(2)}
                                            </div>
                                            <div className="text-xs text-gray-500">kcal/mol</div>
                                        </div>

                                        <div>
                                            <div className="text-sm text-gray-600 mb-1">Ensemble Coverage</div>
                                            <div className="text-3xl font-bold text-gray-900">
                                                {jobStatus.results.ensemble_sampling.coverage_percent.toFixed(1)}%
                                            </div>
                                            <div className="text-xs text-gray-500">
                                                {jobStatus.results.ensemble_sampling.unique_conformers_sampled} sampled
                                            </div>
                                        </div>
                                    </div>
                                </CardContent>
                            </Card>

                            {/* Symbolic Regression */}
                            <Card>
                                <CardHeader>
                                    <CardTitle className="flex items-center">
                                        <TrendingUp className="w-6 h-6 mr-2 text-blue-600" />
                                        Symbolic Regression
                                    </CardTitle>
                                </CardHeader>
                                <CardContent>
                                    <div className="space-y-4">
                                        <div className="flex items-center justify-between p-4 bg-green-50 rounded-lg border border-green-200">
                                            <div>
                                                <div className="text-sm text-gray-600">R² Score</div>
                                                <div className="text-4xl font-bold text-green-600 mt-1">
                                                    {jobStatus.results.symbolic_regression.r2_score.toFixed(4)}
                                                </div>
                                            </div>
                                            <div className="text-right">
                                                <div className="text-2xl font-bold text-green-600">
                                                    {jobStatus.results.symbolic_regression.variance_explained_percent.toFixed(1)}%
                                                </div>
                                                <div className="text-xs text-gray-600">Variance Explained</div>
                                            </div>
                                        </div>

                                        <div className="p-4 bg-gray-50 rounded-lg">
                                            <div className="text-sm text-gray-600 mb-2">Discovered Equation</div>
                                            <div className="font-mono text-sm text-gray-900 break-all">
                                                {jobStatus.results.symbolic_regression.equation}
                                            </div>
                                        </div>

                                        <div className="grid grid-cols-2 gap-4">
                                            <div className="p-3 bg-white rounded-lg border border-gray-200">
                                                <div className="text-xs text-gray-600">Polynomial Degree</div>
                                                <div className="text-xl font-semibold text-gray-900 mt-1">
                                                    {jobStatus.results.symbolic_regression.degree}
                                                </div>
                                            </div>
                                            <div className="p-3 bg-white rounded-lg border border-gray-200">
                                                <div className="text-xs text-gray-600">Features Used</div>
                                                <div className="text-xl font-semibold text-gray-900 mt-1">
                                                    {jobStatus.results.symbolic_regression.features.length}
                                                </div>
                                            </div>
                                        </div>
                                    </div>
                                </CardContent>
                            </Card>

                            {/* IDP Metrics */}
                            <Card>
                                <CardHeader>
                                    <CardTitle>IDP Characterization</CardTitle>
                                </CardHeader>
                                <CardContent>
                                    <div className="grid grid-cols-3 gap-4">
                                        <div className="p-4 bg-gray-50 rounded-lg">
                                            <div className="text-sm text-gray-600">Mean RMSF</div>
                                            <div className="text-2xl font-bold text-gray-900 mt-1">
                                                {jobStatus.results.idp_metrics.mean_rmsf.toFixed(2)} Å
                                            </div>
                                        </div>
                                        <div className="p-4 bg-gray-50 rounded-lg">
                                            <div className="text-sm text-gray-600">Mean Rg</div>
                                            <div className="text-2xl font-bold text-gray-900 mt-1">
                                                {jobStatus.results.idp_metrics.mean_rg.toFixed(2)} Å
                                            </div>
                                        </div>
                                        <div className="p-4 bg-gray-50 rounded-lg">
                                            <div className="text-sm text-gray-600">Rg Std Dev</div>
                                            <div className="text-2xl font-bold text-gray-900 mt-1">
                                                {jobStatus.results.idp_metrics.std_rg.toFixed(2)} Å
                                            </div>
                                        </div>
                                    </div>
                                </CardContent>
                            </Card>

                            {/* Action Buttons */}
                            <div className="flex gap-4">
                                <Button onClick={() => router.push('/')} className="flex-1">
                                    Start New Job
                                </Button>
                            </div>
                        </div>
                    )}

                    {/* Error State */}
                    {isFailed && (
                        <Card className="border-red-200 bg-red-50">
                            <CardHeader>
                                <CardTitle className="text-red-800">Job Failed</CardTitle>
                            </CardHeader>
                            <CardContent>
                                <p className="text-red-700">
                                    {jobStatus.error_message || 'An unknown error occurred during job execution.'}
                                </p>
                                <Button onClick={() => router.push('/')} className="mt-4">
                                    Start New Job
                                </Button>
                            </CardContent>
                        </Card>
                    )}
                </div>
            </div>
        </div>
    )
}
