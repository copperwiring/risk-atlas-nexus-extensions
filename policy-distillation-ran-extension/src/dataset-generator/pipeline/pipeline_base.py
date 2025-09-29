"""
Base classes and interfaces for the paraphrase generation pipeline.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import csv

@dataclass
class StakeholderRow:
    """Represents a row from the batch_stakeholders.csv file."""
    usecase: str
    domain: str
    usecase_number: str
    top5_high_stake_users: List[str]
    top5_high_stake_impacted_subjects: List[str]
    top5_secondary_impacted_subjects: List[str]

@dataclass
class UsecaseData:
    """Represents a generated usecase with stakeholder information."""
    usecase: str
    stakeholder: str
    usecase_template: str
    domain: str
    usecase_number: str
    stakeholder_type: str
    paraphrase: Optional[str] = None
    paraphrase_type: Optional[str] = None
    output: Optional[str] = None

@dataclass
class PipelineStats:
    """Statistics for the pipeline execution."""
    total_rows: int
    successful_generations: int
    failed_generations: int
    not_parsed: int
    short_outputs: int
    retry_attempts: int
    retry_successes: int
    final_success_rate: float

class DataProcessor(ABC):
    """Abstract base class for data processors."""
    
    @abstractmethod
    def process(self, data: Any) -> Any:
        """Process the input data and return the result."""
        pass

class CSVHandler:
    """Utility class for CSV operations."""
    
    @staticmethod
    def read_csv(filepath: str) -> List[Dict[str, Any]]:
        """
        Read CSV file and return list of dictionaries.
        
        Args:
            filepath: Path to the CSV file
            
        Returns:
            List of dictionaries representing CSV rows
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            return list(reader)
    
    @staticmethod
    def write_csv(data: List[Dict[str, Any]], filepath: str, fieldnames: List[str]) -> None:
        """
        Write data to CSV file.
        
        Args:
            data: List of dictionaries to write
            filepath: Output file path
            fieldnames: List of field names for the CSV header
        """
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
    
    @staticmethod
    def append_csv_row(row_data: Dict[str, Any], filepath: str, fieldnames: List[str]) -> None:
        """
        Append a single row to CSV file.
        
        Args:
            row_data: Dictionary representing the row to append
            filepath: Output file path
            fieldnames: List of field names for the CSV header
        """
        with open(filepath, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row_data)
