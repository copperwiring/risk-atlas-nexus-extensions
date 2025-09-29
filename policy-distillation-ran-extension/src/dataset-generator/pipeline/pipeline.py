"""
Main pipeline orchestrator for the paraphrase generation system.
"""

import os
import argparse
import textwrap
from typing import List, Optional

from pipeline_base import PipelineStats, UsecaseData, StakeholderRow
from processors import StakeholderDataLoader, UsecaseGenerator, OutputExtractor, FailedRowRetrier
from analyzer import DatasetAnalyzer, DatasetExporter

DEFAULT_TEXT_MODEL = "gpt-4o-mini"

class ParaphrasePipeline:
    """Main pipeline orchestrator that coordinates all processing steps."""
    
    def __init__(self, 
                 model: str = DEFAULT_TEXT_MODEL,
                 prompts_file: str = "paraphrase_prompts.json",
                 seed: int = 42,
                 max_retries: int = 2,
                 generate_paraphrases: bool = True):
        """
        Initialize the pipeline.
        
        Args:
            model: OpenAI model to use
            prompts_file: Path to paraphrase prompts JSON file
            seed: Random seed for reproducibility
            max_retries: Maximum number of retry attempts for failed generations
            generate_paraphrases: Whether to generate paraphrases or just process raw data
        """
        self.model = model
        self.prompts_file = prompts_file
        self.seed = seed
        self.max_retries = max_retries
        self.generate_paraphrases = generate_paraphrases
        
        # Initialize processors
        self.data_loader = StakeholderDataLoader()
        self.usecase_generator = UsecaseGenerator(
            model=model, 
            prompts_file=prompts_file, 
            seed=seed,
            generate_paraphrases=generate_paraphrases
        )
        self.output_extractor = OutputExtractor()
        self.retrier = FailedRowRetrier(
            model=model, 
            prompts_file=prompts_file, 
            seed=seed,
            max_retries=max_retries
        )
        self.analyzer = DatasetAnalyzer()
        self.exporter = DatasetExporter()
    
    def run_full_pipeline(self, 
                         input_file: str, 
                         output_file: str,
                         specific_row: Optional[int] = None,
                         max_rows: Optional[int] = None) -> PipelineStats:
        """
        Run the complete pipeline from input CSV to final dataset.
        
        Args:
            input_file: Path to input batch_stakeholders.csv file
            output_file: Path to output final dataset CSV file
            specific_row: Optional specific row number to process (1-based)
            max_rows: Optional maximum number of rows to process (useful for testing)
            
        Returns:
            PipelineStats object with execution statistics
        """
        print(f" Starting Paraphrase Generation Pipeline")
        print(f"Input: {input_file}")
        print(f"Output: {output_file}")
        print(f"Model: {self.model}")
        print(f"Generate paraphrases: {self.generate_paraphrases}")
        if specific_row:
            print(f"Processing specific row: {specific_row}")
        print(f"Random seed: {self.seed}")
        print("-" * 60)
        
        # Update usecase generator with output file for incremental writing
        if self.generate_paraphrases:
            self.usecase_generator.output_file = output_file
        
        # Step 1: Load stakeholder data
        print("📁 Step 1: Loading stakeholder data...")
        stakeholder_rows = self.data_loader.process(input_file)
        
        # Filter to specific row if requested
        if specific_row is not None:
            if specific_row < 1 or specific_row > len(stakeholder_rows):
                raise ValueError(f"Row number {specific_row} is out of range. Available rows: 1-{len(stakeholder_rows)}")
            stakeholder_rows = [stakeholder_rows[specific_row - 1]]
            print(f"Processing only row {specific_row}: {stakeholder_rows[0].usecase}")
        elif max_rows is not None:
            if max_rows > 0:
                stakeholder_rows = stakeholder_rows[:max_rows]
                print(f"Processing first {len(stakeholder_rows)} rows (limited by max_rows={max_rows})")
        
        print(f"Loaded {len(stakeholder_rows)} stakeholder rows")
        
        # Step 2: Generate usecases with paraphrases (with incremental CSV writing)
        print("\\n🔄 Step 2: Generating usecases and paraphrases...")
        print("   (Data will be written to CSV incrementally as generated)")
        usecase_data_list = self.usecase_generator.process(stakeholder_rows)
        print(f"Generated {len(usecase_data_list)} usecase entries")
        
        # Step 3: Extract outputs from paraphrases (if paraphrases were generated)
        if self.generate_paraphrases:
            print("\\n📝 Step 3: Extracting outputs from paraphrases...")
            usecase_data_list = self.output_extractor.process(usecase_data_list)
            
            # Step 4: Retry failed generations
            print("\\n🔁 Step 4: Retrying failed generations...")
            usecase_data_list, retry_attempts, retry_successes = self.retrier.process(usecase_data_list)
            print(f"Retry attempts: {retry_attempts}, Successes: {retry_successes}")
        else:
            retry_attempts = 0
            retry_successes = 0
        
        # Step 5: Analyze results
        print("\\n📊 Step 5: Analyzing results...")
        stats = self.analyzer.analyze_dataset(usecase_data_list)
        stats.retry_attempts = retry_attempts
        stats.retry_successes = retry_successes
        
        # Update final success rate
        if stats.total_rows > 0:
            stats.final_success_rate = (stats.successful_generations / stats.total_rows) * 100
        
        # Step 6: Export results
        print("\\n💾 Step 6: Exporting results...")
        self.exporter.export_to_csv(usecase_data_list, output_file)
        
        # Export statistics
        stats_file = output_file.replace('.csv', '_stats.txt')
        self.exporter.export_statistics_to_file(stats, stats_file)
        
        # Print final analysis
        self.analyzer.print_analysis_report(stats, show_examples=True, usecase_data_list=usecase_data_list)
        
        print(f"\\n✅ Pipeline completed successfully!")
        print(f"📄 Final dataset: {output_file}")
        print(f"📄 Statistics: {stats_file}")
        
        return stats
    
    def run_analysis_only(self, dataset_file: str) -> PipelineStats:
        """
        Run only the analysis step on an existing dataset.
        
        Args:
            dataset_file: Path to existing dataset CSV file
            
        Returns:
            PipelineStats object with analysis results
        """
        print(f"📊 Running analysis on existing dataset: {dataset_file}")
        
        # Load existing data
        from pipeline_base import CSVHandler
        data_dicts = CSVHandler.read_csv(dataset_file)
        
        # Convert to UsecaseData objects
        usecase_data_list = []
        for data_dict in data_dicts:
            usecase_data = UsecaseData(
                usecase=data_dict.get('usecase', ''),
                stakeholder=data_dict.get('stakeholder', ''),
                usecase_template=data_dict.get('usecase_template', ''),
                domain=data_dict.get('domain', ''),
                usecase_number=data_dict.get('usecase_number', ''),
                stakeholder_type=data_dict.get('stakeholder_type', ''),
                paraphrase=data_dict.get('paraphrase'),
                paraphrase_type=data_dict.get('paraphrase_type'),
                output=data_dict.get('output')
            )
            usecase_data_list.append(usecase_data)
        
        # Analyze
        stats = self.analyzer.analyze_dataset(usecase_data_list)
        self.analyzer.print_analysis_report(stats, show_examples=True, usecase_data_list=usecase_data_list)
        
        return stats

def main():
    """Main entry point for the pipeline."""
    parser = argparse.ArgumentParser(
        description="Complete paraphrase generation pipeline.",
        epilog=textwrap.dedent('''
Examples:
  # Run full pipeline
  python pipeline.py --input batch_stakeholders.csv --output final_dataset.csv
  
  # Process specific row only
  python pipeline.py --input batch_stakeholders.csv --output final_dataset.csv --row-number 2
  
  # Use different model
  python pipeline.py --input batch_stakeholders.csv --output final_dataset.csv --model gpt-4o
  
  # Analyze existing dataset
  python pipeline.py --analyze-only --input final_dataset.csv
  
  # Skip paraphrase generation (just process raw data)
  python pipeline.py --input batch_stakeholders.csv --output raw_dataset.csv --no-paraphrase
        '''),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--input', required=True, help='Input CSV file (batch_stakeholders.csv or dataset for analysis)')
    parser.add_argument('--output', default='outputs/final_dataset.csv', help='Output CSV file name')
    parser.add_argument('--model', default=DEFAULT_TEXT_MODEL, help='OpenAI model to use')
    parser.add_argument('--prompts-file', default='config/paraphrase_prompts.json', help='JSON file containing paraphrase prompts')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--max-retries', type=int, default=2, help='Maximum number of retry attempts')
    parser.add_argument('--row-number', type=int, help='Process only specific row number (1-based index)')
    parser.add_argument('--max-rows', type=int, help='Process only first N rows (useful for testing)')
    parser.add_argument('--paraphrase', action='store_true', default=True, help='Generate paraphrases (default)')
    parser.add_argument('--no-paraphrase', action='store_false', dest='paraphrase', help='Skip paraphrase generation')
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze existing dataset (no generation)')
    
    args = parser.parse_args()
    
    try:
        pipeline = ParaphrasePipeline(
            model=args.model,
            prompts_file=args.prompts_file,
            seed=args.seed,
            max_retries=args.max_retries,
            generate_paraphrases=args.paraphrase
        )
        
        if args.analyze_only:
            pipeline.run_analysis_only(args.input)
        else:
            pipeline.run_full_pipeline(
                input_file=args.input,
                output_file=args.output,
                specific_row=args.row_number,
                max_rows=args.max_rows
            )
    
    except FileNotFoundError as e:
        print(f"❌ Error: File not found - {e}")
    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()
