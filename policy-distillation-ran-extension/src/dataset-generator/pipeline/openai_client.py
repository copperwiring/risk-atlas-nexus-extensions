"""
OpenAI client wrapper and paraphrase generation functionality.
"""

import json
import os
import random
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

from utils import clean_value

DEFAULT_TEXT_MODEL = "gpt-4o-mini"

class OpenAIClient:
    """Wrapper for OpenAI API client with configuration management."""
    
    def __init__(self, model: str = DEFAULT_TEXT_MODEL, seed: int = 42):
        """
        Initialize OpenAI client.
        
        Args:
            model: OpenAI model name to use
            seed: Random seed for reproducibility
        """
        self.model = model
        self.seed = seed
        self._setup_environment()
        self._initialize_client()
    
    def _setup_environment(self) -> None:
        """Setup environment variables and random seed."""
        random.seed(self.seed)
        os.environ['PYTHONHASHSEED'] = str(self.seed)
        load_dotenv()
    
    def _initialize_client(self) -> None:
        """Initialize the OpenAI client."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Missing OPENAI_API_KEY environment variable")
        
        base_url = os.getenv("OPENAI_BASE_URL")
        if base_url:
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = OpenAI(api_key=api_key)
    
    def generate_paraphrase(self, usecase: str, prompt_config: Dict[str, Any]) -> str:
        """
        Generate a paraphrase using the given prompt configuration.
        
        Args:
            usecase: The usecase text to paraphrase
            prompt_config: Configuration containing prompt template, example, and definition
            
        Returns:
            Generated paraphrase text
        """
        # Join the prompt array into a single string
        if isinstance(prompt_config['prompt'], list):
            prompt_template = "\\n".join(prompt_config['prompt'])
        else:
            prompt_template = prompt_config['prompt']
        
        # Join the example array into a single string  
        if isinstance(prompt_config['example'], list):
            example_text = "\\n".join(prompt_config['example'])
        else:
            example_text = prompt_config['example']
        
        # Format the prompt with definition, example, and usecase
        prompt = prompt_template.format(
            definition=prompt_config['definition'],
            example=example_text,
            usecase=usecase
        )
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,  # Lower temperature for more focused output
            max_tokens=150,
        )

        return clean_value(response.choices[0].message.content.strip())

class ParaphrasePromptManager:
    """Manager for paraphrase prompts from JSON configuration."""
    
    def __init__(self, prompts_file: str):
        """
        Initialize with prompts file.
        
        Args:
            prompts_file: Path to JSON file containing paraphrase prompts
        """
        self.prompts_file = prompts_file
        self.prompts = self._load_prompts()
    
    def _load_prompts(self) -> Dict[str, Any]:
        """
        Load paraphrase prompts from JSON file.
        
        Returns:
            Dictionary of prompt configurations
        """
        with open(self.prompts_file, 'r') as f:
            return json.load(f)
    
    def get_prompt_config(self, paraphrase_type: str) -> Dict[str, Any]:
        """
        Get prompt configuration for a specific paraphrase type.
        
        Args:
            paraphrase_type: Type of paraphrase to get config for (can be prompt key or type value)
            
        Returns:
            Prompt configuration dictionary
            
        Raises:
            KeyError: If paraphrase_type is not found
        """
        # First try direct lookup (for prompt keys like "paraphrase_1")
        if paraphrase_type in self.prompts:
            return self.prompts[paraphrase_type]
        
        # If not found, search by type value (for stored types like "semantic_based_change")
        for prompt_key, config in self.prompts.items():
            if config.get('type') == paraphrase_type:
                return config
        
        # If still not found, raise error
        raise KeyError(f"Unknown paraphrase type: {paraphrase_type}")
    
    def get_all_types(self) -> list:
        """
        Get all available paraphrase types.
        
        Returns:
            List of paraphrase type names
        """
        return list(self.prompts.keys())
    
    def get_prompts_dict(self) -> Dict[str, Any]:
        """
        Get the complete prompts dictionary.
        
        Returns:
            Dictionary of all prompt configurations
        """
        return self.prompts
