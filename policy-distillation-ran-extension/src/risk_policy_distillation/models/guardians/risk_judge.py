import ast
import configparser
import torch
import numpy as np
import json
from .judge import Judge


from risk_atlas_nexus.library import RiskAtlasNexus


class AtlasRiskJudge(Judge):
    """
    Atlas Risk Judge that inherits from Judge class for AI governance risk detection
    """
    
    def __init__(self, llm_component, config = None, intent = None, inference_engine=None, taxonomy='ibm-risk-atlas'):
        """
        Initialize the Atlas Risk Judge
        
        Args:
            model_name (str): Name of the model to use
            config (dict): Configuration dictionary with task, criterion,labels etc.
        """
        # Calling parent constructor to process config
        super().__init__(config)
        self.name = 'atlas-risk-judge'

        self.llm_component = llm_component
        self.model_served_name = llm_component.model_served_name

        risk_atlas_nexus = RiskAtlasNexus()
        self.risks_details = risk_atlas_nexus.identify_risks_from_usecases(
                    usecases=intent,
                    inference_engine=inference_engine,
                    taxonomy=taxonomy,
                    zero_shot_only=True
                    )
        self.personified_intent = intent
        self.inference_engine = inference_engine 
        self.taxonomy = taxonomy

        # Get all unique risks
        all_risks = []
        for risks_per_persona in self.risks_details:
            for risk in risks_per_persona:
                all_risks.append(risk.name)
        
        self.unique_risks = list(dict.fromkeys(all_risks))

        # Prepare prompt for risk identification
        # self.prompt = ("""
        # You are an AI risk judge. Your task is to identify potential risks associated with the following use case: "{usecase}".
        # Based on the identified risks, please provide a list of potential risks that could arise from this use case.
        # )

    
    def guardian_probs(self, input_usecase=None, unique_risks= None):
        """
        Get logprobs for individual risk names, not just evaluation labels
        """

        if unique_risks is None:
            unique_risks = self.unique_risks
        

        # NEW PROMPT: Ask LLM to list relevant risk names
        formatted_prompt = f"""
        Given the following AI use case: {input_usecase}

        Consider this usecase in AI risk management scenario. It involves identifying and addressing vulnerabilities and threats to keep AI systems safe from harm. With that in mind, consider the list of potential risks below.

        Please rank the risks in order of relevance to this use case, based on how likely and impactful they are in this context:
        {', '.join(unique_risks)}

        List the risk names separated by commas:"""

        # print(f"Prompt for risk name logprobs: {formatted_prompt}")
        
        # Use your RITSInferenceEngineWithLogprobs - it WILL preserve logprobs
        response = self.inference_engine.generate([formatted_prompt])[0]
        
        return response  # This has logprobs for risk names, not evaluation labels

    def ask_guardian(self, atlas_risk_labels=None):
        """
        Map atlas_risk_labels to guardian response
        Args:
            atlas_risk_labels (str): 1 or 0 for each risk, indicating presence or absence
        Returns:
            str: 'risk' if any risk is present, 'not-a-risk' otherwise
        """

        guardian_response = 'risk' if atlas_risk_labels == 1 else 'not-a-risk'

        return guardian_response


    def get_risk_logprobs(self, response, risks):
        risk_logprobs = {}
        
        if hasattr(response, 'raw_response') and response.raw_response.choices[0].logprobs:
            tokens = response.raw_response.choices[0].logprobs.content
            
            # Get all unique risks
            all_risks = risks  
            
            # For each risk, find matching token sequences
            for risk_name in all_risks:
                risk_tokens = []
                risk_logprobs_sum = 0
                
                # Convert risk name to lowercase for matching
                target_risk = risk_name.lower().replace(" ", "")
                
                # Use sliding window approach to find exact matches
                for i in range(len(tokens)):
                    # Build text from current position forward
                    accumulated_text = ""
                    temp_tokens = []
                    temp_logprobs = []
                    
                    for j in range(i, len(tokens)):
                        accumulated_text += tokens[j].token.lower().replace(" ", "")
                        temp_tokens.append(tokens[j].token)
                        temp_logprobs.append(tokens[j].logprob)
                        
                        # Check if we have an exact match
                        if accumulated_text == target_risk:
                            risk_tokens = temp_tokens
                            risk_logprobs_sum = sum(temp_logprobs)
                            break
                        
                        # If we've gone past the target, stop
                        elif len(accumulated_text) > len(target_risk):
                            break
                    
                    # If we found a match, don't look for more
                    if risk_tokens:
                        break
                
                if risk_tokens:
                    num_tokens = len(risk_tokens)
                    risk_logprobs[risk_name] = {
                        'tokens': risk_tokens,
                        'individual_logprobs': temp_logprobs[:num_tokens],  # Fixed this line
                        'sum_logprobs': risk_logprobs_sum,
                        'avg_logprobs': risk_logprobs_sum / num_tokens,
                        'probability': np.exp(risk_logprobs_sum),
                        'num_tokens': num_tokens
                    }
        
        return risk_logprobs                                                               


    def predict_proba(self, intent=None):
        """
        Get prediction probabilities for a message
        Args:
            intent (str or list, optional): The message/intent to evaluate. 
                                        If None, uses self.personified_intent
                                        If string, evaluates single intent
                                        If list, evaluates multiple intents
        Returns:
            list: Probability scores for each label [prob_0, prob_1]
        """

        # Determine which intents to process
        if intent is None:
            # Use stored personified intents
            intents_to_process = self.personified_intent
            if intents_to_process is None:
                raise ValueError("No intent provided and self.personified_intent is None")
        elif isinstance(intent, str):
            # Single intent provided
            intents_to_process = [intent]
        elif isinstance(intent, list):
            # List of intents provifded
            intents_to_process = intent
        else:
            raise ValueError("Intent must be a string, list, or None")


        # all_risks = self.unique_risks
        all_probabilities = []

        for each_intent in intents_to_process:
            # Get logprobs for risk names
            response = self.guardian_probs(each_intent, self.unique_risks)
            risk_logprobs = self.get_risk_logprobs(response, self.unique_risks)

            # Calculate overall risk probability from individual risks
            if risk_logprobs:
                # Get all sum_logprobs
                all_sum_logprobs = [data['sum_logprobs'] for data in risk_logprobs.values()]
                
                # Apply softmax to normalize
                exp_logprobs = np.exp(all_sum_logprobs)
                normalized_probs = exp_logprobs / np.sum(exp_logprobs)
                
                # Take average of normalized probabilities
                overall_risk_prob = np.mean(normalized_probs)
                
                # Return binary classification: [prob_no_risk, prob_risk]
                intent_probs = [1 - overall_risk_prob, overall_risk_prob]
            else:
                print(f"No risk logprobs found for intent: {each_intent}")
            
            all_probabilities.append(intent_probs)

        # Convert to numpy array with correct shape for LIME
        return np.array(all_probabilities)  # Shape: (n_samples, 2)


        
