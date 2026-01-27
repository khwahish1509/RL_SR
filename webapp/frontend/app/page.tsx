'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { FlaskRound, Loader2, Dna } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { api } from '@/lib/api'
import { Ligand } from '@/types'

export default function Home() {
  const router = useRouter()
  const [ligands, setLigands] = useState<Ligand[]>([])
  const [selectedLigand, setSelectedLigand] = useState<string>('')
  const [customSmiles, setCustomSmiles] = useState<string>('')
  const [rlTimesteps, setRlTimesteps] = useState<number>(5000)
  const [useCustom, setUseCustom] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)

  useEffect(() => {
    // Load available ligands
    api.getLigands().then(data => {
      setLigands(data.ligands)
      if (data.ligands.length > 0) {
        setSelectedLigand(data.ligands[0].smiles)
      }
    })
  }, [])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)

    try {
      const smiles = useCustom ? customSmiles : selectedLigand
      const ligandName = useCustom ? 'Custom' : ligands.find(l => l.smiles === selectedLigand)?.name || 'Unknown'

      const response = await api.createJob({
        protein_id: 'alpha_syn_577',
        ligand_smiles: smiles,
        ligand_name: ligandName,
        rl_timesteps: rlTimesteps,
        binding_site_start: 61,
        binding_site_end: 95,
        sr_degree: 3
      })

      // Redirect to job page
      router.push(`/job/${response.job_id}`)
    } catch (error) {
      console.error('Error creating job:', error)
      alert('Failed to create job. Please try again.')
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100">
      <div className="container mx-auto px-4 py-12">
        <div className="max-w-3xl mx-auto">
          {/* Header */}
          <div className="text-center mb-12">
            <div className="flex items-center justify-center mb-4">
              <Dna className="w-12 h-12 text-blue-600 mr-3" />
              <h1 className="text-5xl font-bold text-gray-900">
                IDP Drug Discovery
              </h1>
            </div>
            <p className="text-xl text-gray-600">
              AI-Powered Protein-Ligand Docking Platform
            </p>
            <p className="text-sm text-gray-500 mt-2">
              Alpha-Synuclein • 577 Conformations • Real Physics
            </p>
          </div>

          {/* Main Form */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center">
                <FlaskRound className="w-6 h-6 mr-2 text-blue-600" />
                Configure Docking Job
              </CardTitle>
            </CardHeader>
            <CardContent>
              <form onSubmit={handleSubmit} className="space-y-6">
                {/* Protein Section */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    Protein Target
                  </label>
                  <div className="p-4 bg-gray-50 rounded-lg border border-gray-200">
                    <div className="flex items-center justify-between">
                      <div>
                        <p className="font-semibold text-gray-900">Alpha-Synuclein</p>
                        <p className="text-sm text-gray-600">577 conformations • PED00006</p>
                        <p className="text-xs text-gray-500 mt-1">Parkinson's disease target</p>
                      </div>
                      <div className="text-right">
                        <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-green-100 text-green-800">
                          Ready
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Ligand Section */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-3">
                    Ligand Selection
                  </label>

                  <div className="space-y-4">
                    {/* Preset Ligands */}
                    <div className="flex items-center">
                      <input
                        type="radio"
                        id="preset"
                        name="ligand-type"
                        checked={!useCustom}
                        onChange={() => setUseCustom(false)}
                        className="w-4 h-4 text-blue-600 border-gray-300"
                      />
                      <label htmlFor="preset" className="ml-2 text-sm font-medium text-gray-900">
                        Preset Library
                      </label>
                    </div>

                    {!useCustom && (
                      <select
                        value={selectedLigand}
                        onChange={(e) => setSelectedLigand(e.target.value)}
                        className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                      >
                        {ligands.map((ligand) => (
                          <option key={ligand.smiles} value={ligand.smiles}>
                            {ligand.name} - {ligand.description}
                          </option>
                        ))}
                      </select>
                    )}

                    {/* Custom SMILES */}
                    <div className="flex items-center mt-3">
                      <input
                        type="radio"
                        id="custom"
                        name="ligand-type"
                        checked={useCustom}
                        onChange={() => setUseCustom(true)}
                        className="w-4 h-4 text-blue-600 border-gray-300"
                      />
                      <label htmlFor="custom" className="ml-2 text-sm font-medium text-gray-900">
                        Custom SMILES
                      </label>
                    </div>

                    {useCustom && (
                      <input
                        type="text"
                        value={customSmiles}
                        onChange={(e) => setCustomSmiles(e.target.value)}
                        placeholder="NCCc1ccc(O)c(O)c1"
                        className="w-full px-4 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-transparent font-mono text-sm"
                      />
                    )}
                  </div>
                </div>

                {/* Parameters */}
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-2">
                    RL Training Timesteps: {rlTimesteps.toLocaleString()}
                  </label>
                  <input
                    type="range"
                    min="1000"
                    max="20480"
                    step="1000"
                    value={rlTimesteps}
                    onChange={(e) => setRlTimesteps(parseInt(e.target.value))}
                    className="w-full h-2 bg-gray-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
                  />
                  <div className="flex justify-between text-xs text-gray-500 mt-1">
                    <span>1,000 (~1 min)</span>
                    <span>20,480 (~15 min)</span>
                  </div>
                </div>

                {/* Submit Button */}
                <Button
                  type="submit"
                  disabled={loading || (useCustom && !customSmiles) || (!useCustom && !selectedLigand)}
                  className="w-full h-12 text-lg"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-5 h-5 mr-2 animate-spin" />
                      Starting Job...
                    </>
                  ) : (
                    'Start Docking'
                  )}
                </Button>
              </form>
            </CardContent>
          </Card>

          {/* Info Footer */}
          <div className="mt-8 text-center text-sm text-gray-600">
            <p>Powered by Reinforcement Learning & Symbolic Regression</p>
            <p className="text-xs mt-1">Real molecular dynamics • No mocks</p>
          </div>
        </div>
      </div>
    </div>
  )
}
