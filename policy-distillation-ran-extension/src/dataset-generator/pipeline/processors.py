"""
Data processors for the paraphrase generation pipeline.
"""

import os
import csv
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

from pipeline_base import DataProcessor, StakeholderRow, UsecaseData, CSVHandler
from utils import (
    parse_stakeholder_list, clean_value, extract_output_from_paraphrase,
    needs_retry, generate_usecase_template, apply_stakeholder_to_usecase
)
from openai_client import OpenAIClient, ParaphrasePromptManager

class StakeholderDataLoader(DataProcessor):
    """Loads and parses stakeholder data from CSV."""
    
    def process(self, filepath: str) -> List[StakeholderRow]:
        """
        Load stakeholder data from CSV file.
        
        Args:
            filepath: Path to the batch_stakeholders.csv file
            
        Returns:
            List of StakeholderRow objects
        """
        rows = CSVHandler.read_csv(filepath)
        stakeholder_rows = []
        
        for row in rows:
            stakeholder_row = StakeholderRow(
                usecase=row.get('usecase', '').strip(),
                domain=row.get('domain', '').strip(),
                usecase_number=row.get('usecase_number', '').strip(),
                top5_high_stake_users=parse_stakeholder_list(row.get('top5_high_stake_users', '')),
                top5_high_stake_impacted_subjects=parse_stakeholder_list(row.get('top5_high_stake_impacted_subjects', '')),
                top5_secondary_impacted_subjects=parse_stakeholder_list(row.get('top5_secondary_impacted_subjects', ''))
            )
            stakeholder_rows.append(stakeholder_row)
        
        return stakeholder_rows

class UsecaseGenerator(DataProcessor):
    """Generates usecase data with paraphrases."""
    
    def __init__(self, model: str, prompts_file: str, seed: int = 42, generate_paraphrases: bool = True, output_file: str = None):
        """
        Initialize the usecase generator.
        
        Args:
            model: OpenAI model to use
            prompts_file: Path to paraphrase prompts JSON file
            seed: Random seed for reproducibility
            generate_paraphrases: Whether to generate paraphrases
            output_file: Optional output file to write data incrementally
        """
        self.model = model
        self.prompts_file = prompts_file
        self.seed = seed
        self.generate_paraphrases = generate_paraphrases
        self.output_file = output_file
        
        if self.generate_paraphrases:
            self.client = OpenAIClient(model=model, seed=seed)
            self.prompt_manager = ParaphrasePromptManager(prompts_file)
        
        # Initialize CSV file if output_file is provided
        if self.output_file:
            self._initialize_csv_file()
    
    
    def _initialize_csv_file(self):
        """Initialize the CSV file with headers."""
        fieldnames = ['usecase', 'stakeholder', 'usecase_template', 'domain', 'usecase_number', 'stakeholder_type']
        if self.generate_paraphrases:
            fieldnames.extend(['paraphrase', 'paraphrase_type', 'output', 'success'])
        
        with open(self.output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        
        print(f"📝 Initialized CSV file: {self.output_file}")
    
    def _write_usecase_to_csv(self, usecase_data: UsecaseData):
        """Write a single usecase data entry to CSV file."""
        if not self.output_file:
            return
            
        from dataclasses import asdict
        from utils import needs_retry
        
        # Convert to dict and filter out None values
        usecase_dict = asdict(usecase_data)
        usecase_dict = {k: v for k, v in usecase_dict.items() if v is not None}
        
        # Add success column (1 for success, 0 for failure)
        if self.generate_paraphrases:
            output_value = usecase_data.output or ""
            usecase_dict['success'] = 0 if needs_retry(output_value) else 1
        
        # Append to CSV file
        fieldnames = ['usecase', 'stakeholder', 'usecase_template', 'domain', 'usecase_number', 'stakeholder_type']
        if self.generate_paraphrases:
            fieldnames.extend(['paraphrase', 'paraphrase_type', 'output', 'success'])
        
        # Ensure all fields are present
        for field in fieldnames:
            if field not in usecase_dict:
                usecase_dict[field] = ""
        
        with open(self.output_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(usecase_dict)
    
    def process(self, stakeholder_rows: List[StakeholderRow]) -> List[UsecaseData]:
        """
        Generate usecase data from stakeholder rows.
        
        Args:
            stakeholder_rows: List of stakeholder data
            
        Returns:
            List of generated usecase data
        """
        usecase_data_list = []
        
        # Calculate total items for progress bar
        total_items = self._calculate_total_items(stakeholder_rows)
        
        with tqdm(total=total_items, desc="Generating usecases") as pbar:
            for stakeholder_row in stakeholder_rows:
                usecase_data_list.extend(
                    self._process_stakeholder_row(stakeholder_row, pbar)
                )
        
        return usecase_data_list
    
    def _calculate_total_items(self, stakeholder_rows: List[StakeholderRow]) -> int:
        """Calculate total number of items to process."""
        total = 0
        for row in stakeholder_rows:
            stakeholder_count = (
                len(row.top5_high_stake_users) +
                len(row.top5_high_stake_impacted_subjects) +
                len(row.top5_secondary_impacted_subjects)
            )
            if self.generate_paraphrases:
                total += stakeholder_count * len(self.prompt_manager.get_all_types())
            else:
                total += stakeholder_count
        return total
    
    def _process_stakeholder_row(self, stakeholder_row: StakeholderRow, pbar: tqdm) -> List[UsecaseData]:
        """Process a single stakeholder row."""
        usecase_data_list = []
        
        # Define stakeholder categories
        stakeholder_categories = [
            (stakeholder_row.top5_high_stake_users, 'users'),
            (stakeholder_row.top5_high_stake_impacted_subjects, 'subjects'),
            (stakeholder_row.top5_secondary_impacted_subjects, 'subjects')
        ]
        
        for stakeholders, stakeholder_type in stakeholder_categories:
            usecase_template = generate_usecase_template(stakeholder_row.usecase, stakeholder_type)
            
            for stakeholder in stakeholders:
                usecase_with_stakeholder = apply_stakeholder_to_usecase(usecase_template, stakeholder)
                
                base_data = UsecaseData(
                    usecase=clean_value(usecase_with_stakeholder),
                    stakeholder=clean_value(stakeholder),
                    usecase_template=clean_value(usecase_template),
                    domain=clean_value(stakeholder_row.domain),
                    usecase_number=clean_value(stakeholder_row.usecase_number),
                    stakeholder_type=stakeholder_type
                )
                
                if self.generate_paraphrases:
                    usecase_data_list.extend(
                        self._generate_paraphrases_for_usecase(base_data, usecase_with_stakeholder, pbar)
                    )
                else:
                    usecase_data_list.append(base_data)
                    # Write to CSV immediately if file is specified
                    if self.output_file:
                        self._write_usecase_to_csv(base_data)
                    pbar.update(1)
        
        return usecase_data_list
    
    def _generate_paraphrases_for_usecase(self, base_data: UsecaseData, usecase_with_stakeholder: str, pbar: tqdm) -> List[UsecaseData]:
        """Generate paraphrases for a single usecase."""
        paraphrase_data_list = []
        
        for paraphrase_type in self.prompt_manager.get_all_types():
            prompt_config = self.prompt_manager.get_prompt_config(paraphrase_type)
            
            try:
                paraphrase = self.client.generate_paraphrase(usecase_with_stakeholder, prompt_config)
                
                # Create new usecase data with paraphrase
                usecase_data = UsecaseData(
                    usecase=base_data.usecase,
                    stakeholder=base_data.stakeholder,
                    usecase_template=base_data.usecase_template,
                    domain=base_data.domain,
                    usecase_number=base_data.usecase_number,
                    stakeholder_type=base_data.stakeholder_type,
                    paraphrase=paraphrase,
                    paraphrase_type=prompt_config.get('type', paraphrase_type)
                )
                
                # Extract output immediately
                if usecase_data.paraphrase:
                    from utils import extract_output_from_paraphrase
                    usecase_data.output = extract_output_from_paraphrase(usecase_data.paraphrase)
                else:
                    usecase_data.output = "not-parsed"
                
                paraphrase_data_list.append(usecase_data)
                
                # Write to CSV immediately if file is specified
                if self.output_file:
                    self._write_usecase_to_csv(usecase_data)
                
            except Exception as e:
                print(f"Error generating paraphrase for {usecase_with_stakeholder}: {e}")
                # Add with empty paraphrase
                usecase_data = UsecaseData(
                    usecase=base_data.usecase,
                    stakeholder=base_data.stakeholder,
                    usecase_template=base_data.usecase_template,
                    domain=base_data.domain,
                    usecase_number=base_data.usecase_number,
                    stakeholder_type=base_data.stakeholder_type,
                    paraphrase="",
                    paraphrase_type=prompt_config.get('type', paraphrase_type),
                    output="not-parsed"
                )
                paraphrase_data_list.append(usecase_data)
                
                # Write to CSV immediately if file is specified
                if self.output_file:
                    self._write_usecase_to_csv(usecase_data)
            
            pbar.update(1)
        
        return paraphrase_data_list

class OutputExtractor(DataProcessor):
    """Extracts output from paraphrase text."""
    
    def process(self, usecase_data_list: List[UsecaseData]) -> List[UsecaseData]:
        """
        Extract output from paraphrase text in usecase data.
        
        Args:
            usecase_data_list: List of usecase data with paraphrases
            
        Returns:
            List of usecase data with extracted outputs
        """
        for usecase_data in tqdm(usecase_data_list, desc="Extracting outputs"):
            if usecase_data.paraphrase:
                usecase_data.output = extract_output_from_paraphrase(usecase_data.paraphrase)
            else:
                usecase_data.output = "not-parsed"
        
        return usecase_data_list

class FailedRowRetrier(DataProcessor):
    """Retries failed paraphrase generations."""
    
    def __init__(self, model: str, prompts_file: str, seed: int = 42, max_retries: int = 2):
        """
        Initialize the retry processor.
        
        Args:
            model: OpenAI model to use
            prompts_file: Path to paraphrase prompts JSON file
            seed: Random seed for reproducibility
            max_retries: Maximum number of retry attempts
        """
        self.model = model
        self.prompts_file = prompts_file
        self.seed = seed
        self.max_retries = max_retries
        
        self.client = OpenAIClient(model=model, seed=seed)
        self.prompt_manager = ParaphrasePromptManager(prompts_file)
    
    def process(self, usecase_data_list: List[UsecaseData]) -> Tuple[List[UsecaseData], int, int]:
        """
        Retry failed paraphrase generations.
        
        Args:
            usecase_data_list: List of usecase data to check and retry
            
        Returns:
            Tuple of (updated_usecase_data_list, retry_attempts, retry_successes)
        """
        retry_attempts = 0
        retry_successes = 0
        
        for retry_round in range(self.max_retries):
            failed_items = [item for item in usecase_data_list if needs_retry(item.output or "")]
            
            if not failed_items:
                break
            
            print(f"Retry round {retry_round + 1}: Found {len(failed_items)} failed items")
            
            for item in tqdm(failed_items, desc=f"Retry round {retry_round + 1}"):
                if not item.paraphrase_type:
                    continue
                
                try:
                    prompt_config = self.prompt_manager.get_prompt_config(item.paraphrase_type)
                    new_paraphrase = self.client.generate_paraphrase(item.usecase, prompt_config)
                    new_output = extract_output_from_paraphrase(new_paraphrase)
                    
                    item.paraphrase = new_paraphrase
                    item.output = new_output
                    
                    retry_attempts += 1
                    
                    if not needs_retry(new_output):
                        retry_successes += 1
                    
                except Exception as e:
                    print(f"Error during retry for {item.usecase}: {e}")
                    retry_attempts += 1
        
        return usecase_data_list, retry_attempts, retry_successes
