"""
Analysis and reporting functionality for the pipeline.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import asdict

from pipeline_base import PipelineStats, UsecaseData
from utils import needs_retry, calculate_success_rate

class DatasetAnalyzer:
    """Analyzes dataset statistics and generates reports."""
    
    def analyze_dataset(self, usecase_data_list: List[UsecaseData]) -> PipelineStats:
        """
        Analyze the dataset and generate statistics.
        
        Args:
            usecase_data_list: List of usecase data to analyze
            
        Returns:
            PipelineStats object with analysis results
        """
        total_rows = len(usecase_data_list)
        not_parsed = 0
        short_outputs = 0
        successful_generations = 0
        
        for item in usecase_data_list:
            output_value = item.output or ""
            
            if not output_value or output_value.strip() == "not-parsed":
                not_parsed += 1
            elif len(output_value.strip().split()) <= 6:
                short_outputs += 1
            else:
                successful_generations += 1
        
        failed_generations = not_parsed + short_outputs
        final_success_rate = calculate_success_rate(total_rows, successful_generations)
        
        return PipelineStats(
            total_rows=total_rows,
            successful_generations=successful_generations,
            failed_generations=failed_generations,
            not_parsed=not_parsed,
            short_outputs=short_outputs,
            retry_attempts=0,  # Will be updated by pipeline
            retry_successes=0,  # Will be updated by pipeline
            final_success_rate=final_success_rate
        )
    
    def print_analysis_report(self, stats: PipelineStats, show_examples: bool = True, 
                            usecase_data_list: List[UsecaseData] = None) -> None:
        """
        Print a detailed analysis report.
        
        Args:
            stats: Pipeline statistics
            show_examples: Whether to show examples of failures
            usecase_data_list: List of usecase data for examples
        """
        print(f"\\n{'='*60}")
        print(f"📊 FINAL DATASET ANALYSIS REPORT")
        print(f"{'='*60}")
        
        print(f"Total rows processed: {stats.total_rows}")
        print(f"Successful generations: {stats.successful_generations} ({stats.successful_generations/stats.total_rows*100:.1f}%)")
        print(f"Failed generations: {stats.failed_generations} ({stats.failed_generations/stats.total_rows*100:.1f}%)")
        print(f"  - Not parsed: {stats.not_parsed}")
        print(f"  - Short outputs (≤6 words): {stats.short_outputs}")
        
        if stats.retry_attempts > 0:
            print(f"\\nRetry Statistics:")
            print(f"Total retry attempts: {stats.retry_attempts}")
            print(f"Successful retries: {stats.retry_successes}")
            print(f"Retry success rate: {calculate_success_rate(stats.retry_attempts, stats.retry_successes):.1f}%")
        
        print(f"\\nFinal success rate: {stats.final_success_rate:.1f}%")
        
        if show_examples and usecase_data_list:
            self._print_failure_examples(usecase_data_list)
    
    def _print_failure_examples(self, usecase_data_list: List[UsecaseData]) -> None:
        """Print examples of failed generations."""
        not_parsed_examples = []
        short_examples = []
        
        for i, item in enumerate(usecase_data_list):
            output_value = item.output or ""
            
            if not output_value or output_value.strip() == "not-parsed":
                not_parsed_examples.append((i+1, item.usecase, output_value))
            elif len(output_value.strip().split()) <= 6:
                short_examples.append((i+1, item.usecase, output_value, len(output_value.strip().split())))
        
        if not_parsed_examples:
            print(f"\\n❌ Examples of 'not-parsed' (showing first 3):")
            for i, (row_num, usecase, output) in enumerate(not_parsed_examples[:3]):
                print(f"  Row {row_num}: '{usecase[:40]}...' -> '{output}'")
            if len(not_parsed_examples) > 3:
                print(f"  ... and {len(not_parsed_examples) - 3} more")
        
        if short_examples:
            print(f"\\n⚠️  Examples of short outputs (showing first 3):")
            for i, (row_num, usecase, output, word_count) in enumerate(short_examples[:3]):
                print(f"  Row {row_num}: '{usecase[:30]}...' -> '{output}' ({word_count} words)")
            if len(short_examples) > 3:
                print(f"  ... and {len(short_examples) - 3} more")

class DatasetExporter:
    """Exports dataset to various formats."""
    
    def export_to_csv(self, usecase_data_list: List[UsecaseData], filepath: str) -> None:
        """
        Export usecase data to CSV format.
        
        Args:
            usecase_data_list: List of usecase data to export
            filepath: Output file path
        """
        if not usecase_data_list:
            print("No data to export")
            return
        
        # Convert dataclass instances to dictionaries and add success column
        data_dicts = []
        for item in usecase_data_list:
            item_dict = asdict(item)
            
            # Add success column (1 for success, 0 for failure)
            from utils import needs_retry
            output_value = item.output or ""
            item_dict['success'] = 0 if needs_retry(output_value) else 1
            
            # Remove None values
            item_dict = {k: v for k, v in item_dict.items() if v is not None}
            data_dicts.append(item_dict)
        
        # Determine fieldnames based on available data
        all_fieldnames = set()
        for item_dict in data_dicts:
            all_fieldnames.update(item_dict.keys())
        
        # Order fieldnames logically
        preferred_order = [
            'usecase', 'stakeholder', 'usecase_template', 'domain', 
            'usecase_number', 'stakeholder_type', 'paraphrase', 
            'paraphrase_type', 'output', 'success'
        ]
        
        fieldnames = []
        for field in preferred_order:
            if field in all_fieldnames:
                fieldnames.append(field)
                all_fieldnames.remove(field)
        
        # Add any remaining fields
        fieldnames.extend(sorted(all_fieldnames))
        
        # Ensure all dictionaries have all fields
        for item_dict in data_dicts:
            for field in fieldnames:
                if field not in item_dict:
                    item_dict[field] = ""
        
        from pipeline_base import CSVHandler
        CSVHandler.write_csv(data_dicts, filepath, fieldnames)
        print(f"✅ Dataset exported to: {filepath}")
    
    def export_statistics_to_file(self, stats: PipelineStats, filepath: str) -> None:
        """
        Export statistics to a text file.
        
        Args:
            stats: Pipeline statistics to export
            filepath: Output file path
        """
        with open(filepath, 'w') as f:
            f.write("Pipeline Execution Statistics\\n")
            f.write("="*40 + "\\n")
            f.write(f"Total rows: {stats.total_rows}\\n")
            f.write(f"Successful generations: {stats.successful_generations}\\n")
            f.write(f"Failed generations: {stats.failed_generations}\\n")
            f.write(f"Not parsed: {stats.not_parsed}\\n")
            f.write(f"Short outputs: {stats.short_outputs}\\n")
            f.write(f"Retry attempts: {stats.retry_attempts}\\n")
            f.write(f"Retry successes: {stats.retry_successes}\\n")
            f.write(f"Final success rate: {stats.final_success_rate:.2f}%\\n")
        
        print(f"✅ Statistics exported to: {filepath}")
