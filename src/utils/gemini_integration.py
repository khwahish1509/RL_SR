"""Google Gemini API integration for multimodal protein analysis."""

import os
from pathlib import Path
from typing import Optional, List, Dict, Any
import base64

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-generativeai not installed. Gemini integration unavailable.")


class GeminiAnalyzer:
    """Interface for Gemini API analysis of protein visualizations."""

    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-pro-vision"):
        """
        Initialize Gemini analyzer.

        Args:
            api_key: Gemini API key (defaults to GEMINI_API_KEY env var)
            model: Gemini model to use
        """
        if not GEMINI_AVAILABLE:
            raise ImportError("google-generativeai package required for Gemini integration")

        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        genai.configure(api_key=self.api_key)
        self.model_name = model
        self.model = genai.GenerativeModel(model)

    def analyze_image(
        self, image_path: str, prompt: str = "Analyze this protein structure visualization."
    ) -> str:
        """
        Analyze a single image with Gemini.

        Args:
            image_path: Path to image file
            prompt: Analysis prompt

        Returns:
            Gemini's analysis text
        """
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Load image
        with open(image_path, "rb") as f:
            image_data = f.read()

        # Generate content
        response = self.model.generate_content([prompt, {"mime_type": "image/png", "data": image_data}])

        return response.text

    def analyze_trajectory_video(
        self,
        video_path: str,
        prompt: str = "Track atomic movements and conformational changes in this protein trajectory.",
    ) -> str:
        """
        Analyze protein trajectory video.

        Args:
            video_path: Path to video file
            prompt: Analysis prompt

        Returns:
            Gemini's analysis
        """
        # Note: Video analysis requires uploading to Gemini File API
        # This is a placeholder for the workflow
        raise NotImplementedError("Video analysis requires Gemini File API integration")

    def batch_analyze_conformations(
        self, image_paths: List[str], base_prompt: str = "Describe conformational state:"
    ) -> List[Dict[str, str]]:
        """
        Analyze multiple conformational snapshots.

        Args:
            image_paths: List of image paths
            base_prompt: Base analysis prompt

        Returns:
            List of {image_path, analysis} dictionaries
        """
        results = []

        for img_path in image_paths:
            try:
                analysis = self.analyze_image(img_path, base_prompt)
                results.append({"image_path": img_path, "analysis": analysis, "error": None})
            except Exception as e:
                results.append({"image_path": img_path, "analysis": None, "error": str(e)})

        return results

    def analyze_binding_site(
        self, image_path: str, ligand_name: str = "ligand"
    ) -> Dict[str, Any]:
        """
        Specialized analysis for protein-ligand binding sites.

        Args:
            image_path: Path to binding site visualization
            ligand_name: Name of ligand

        Returns:
            Dictionary with analysis results
        """
        prompt = f"""Analyze this protein-ligand binding site image for {ligand_name}.
        
        Provide:
        1. Key interacting residues visible
        2. Types of interactions (H-bonds, hydrophobic, electrostatic)
        3. Binding pocket characteristics
        4. Potential optimization suggestions
        """

        analysis = self.analyze_image(image_path, prompt)

        return {
            "ligand": ligand_name,
            "image_path": image_path,
            "raw_analysis": analysis,
        }

    def compare_conformations(
        self, image_path1: str, image_path2: str, description: str = ""
    ) -> str:
        """
        Compare two protein conformations.

        Args:
            image_path1: First conformation image
            image_path2: Second conformation image
            description: Context description

        Returns:
            Comparative analysis
        """
        prompt = f"""Compare these two protein conformations{': ' + description if description else ''}.
        
        Identify:
        1. Major structural differences
        2. Regions with largest changes
        3. Functional implications of conformational change
        """

        # Note: Multi-image comparison requires sequential or combined analysis
        analysis1 = self.analyze_image(image_path1, "Describe this protein conformation in detail.")
        analysis2 = self.analyze_image(image_path2, "Describe this protein conformation in detail.")

        # Combine analyses
        combined_prompt = f"""Given these two descriptions of protein conformations:

        Conformation 1: {analysis1}
        
        Conformation 2: {analysis2}
        
        {prompt}
        """

        # Use text model for synthesis
        text_model = genai.GenerativeModel("gemini-pro")
        response = text_model.generate_content(combined_prompt)

        return response.text


def create_gemini_prompt_for_trajectory(
    trajectory_description: str,
    regions_of_interest: List[str] = None,
    specific_questions: List[str] = None,
) -> str:
    """
    Create comprehensive prompt for trajectory analysis.

    Args:
        trajectory_description: Description of the trajectory
        regions_of_interest: Specific regions to focus on (e.g., ['NAC region', 'C-terminus'])
        specific_questions: Specific questions to answer

    Returns:
        Formatted prompt string
    """
    prompt = f"Analyze this protein trajectory: {trajectory_description}\n\n"

    if regions_of_interest:
        prompt += "Focus on these regions:\n"
        for region in regions_of_interest:
            prompt += f"- {region}\n"
        prompt += "\n"

    prompt += "Provide:\n"
    prompt += "1. Overall conformational dynamics\n"
    prompt += "2. Secondary structure changes\n"
    prompt += "3. Notable atomic movements\n"
    prompt += "4. Aggregation-prone configurations (if visible)\n\n"

    if specific_questions:
        prompt += "Answer these specific questions:\n"
        for i, question in enumerate(specific_questions, 1):
            prompt += f"{i}. {question}\n"

    return prompt
