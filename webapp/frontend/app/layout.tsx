import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'IDP Drug Discovery Platform',
  description: 'AI-Powered Protein-Ligand Docking with Reinforcement Learning',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
