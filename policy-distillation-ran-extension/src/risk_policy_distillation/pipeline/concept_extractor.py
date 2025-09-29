import ast
import logging
import os
import re

import pandas as pd
from IPython import embed
from lime.lime_text import LimeTextExplainer
from litellm import verbose_logger
from sentence_transformers import SentenceTransformer
from sympy.physics.optics import lens_formula
from torch.fx.experimental.migrate_gradual_types.constraint_generator import embedding_inference_rule
from tqdm import tqdm

from src.models.components.llms.llm_component import LLMComponent
from src.models.components.reasoner import Reasoner
from src.models.components.summarizer import Summarizer
from src.models.components.verifier import Verifier
from src.models.guardians.judge import Judge

logger = logging.getLogger('logger')


class Extractor:

    def __init__(self, guardian: Judge, llm_component: LLMComponent, risk_type, risk_definition, local_explainer=None, use_atlasrisks=False):
        """
        Local explanation generation component (analogous to CLoVE algorithm)
        :param guardian: LLM-as-a-Judge being explained
        :param llm_component: wrapper component for querying an LLM
        :param risk_type:
        :param risk_definition:
        :param local_explainer:
        """
        self.risk_type = risk_type
        self.expl_model = llm_component
        self.risk_definition = risk_definition
        self.guardian = guardian

        self.reasoner = Reasoner(llm_component, guardian)
        self.summarizer = Summarizer(llm_component)
        self.verifier = Verifier(llm_component)

        self.local_explainer = local_explainer
        self.use_atlasrisks = use_atlasrisks

        # Initialize the sentence transformer model once
        try:
            logger.info("Loading SentenceTransformer model...")
            self.sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SentenceTransformer model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load SentenceTransformer: {e}")
            self.sentence_model = None

    def extract_concepts(self, dataset, save_path, use_lime=False, verbose=False):
        try:
            ds = pd.read_csv(save_path, header=0)
            if len(ds) == dataset.size():
                # if all inputs are processed already
                logger.info('Loaded concepts from {}'.format(save_path))
                return ds
            else:
                # start extracting from the last processed index
                last_index = ds.iloc[-1].Index
                last_id = ds[ds.Index==last_index].index.item() + 1
                logger.info('Loaded concepts from {} inputs. Continuing from index = {}'.format(len(ds), last_index))
                return self._extract_concepts(dataset, save_path, use_lime, verbose, start_id=last_id)

        except FileNotFoundError:
            return self._extract_concepts(dataset, save_path, use_lime, verbose)

    def _extract_concepts(self, dataset, save_path, use_lime=False, verbose=False, start_id=0):
        logger.info('Generating local explanations...')
        for i, row in tqdm(dataset.train[start_id:].iterrows()):
            # generate a message from a dataframe row

            message, lime_input, true_label = dataset.extract_message(row)
            nexus_risk_name = row.get('nexus-risks', '')

            # judge the message using a guardian
            if self.use_atlasrisks:
                # Check: this could be better
                risk_labels = true_label 
                guardian_response = self.guardian.ask_guardian(risk_labels)
            else:
                guardian_response = self.guardian.ask_guardian(message)

            # select important words for each decision using a local explainer such as LIME
            words = None
            if use_lime:
                words = self.local_explainer.explain(lime_input, self.guardian.labels, self.guardian.predict_proba)

            # extract verified supporting and conflicting arguments
            bulletpoints = {}
            # for each label
            for i, d in enumerate(self.guardian.labels):
                # send_message = dataset.build_message_format(message, self.guardian.label_names[d])

                # here also extract nexus risk name if available
                # send_message = dataset.build_message_format(message, f"{self.guardian.label_names[d]} is {nexus_risk_name}")
                # send_message = dataset.build_message_format(message, f"{nexus_risk_name} is {self.guardian.label_names[d]}")
                # def build_message_format(scenario, decision_text, risk_name):
                #     return f"""Scenario: {scenario}, \
                #                 Risk type: {risk_name}, \
                #                 Decision: {decision_text}"""
                
                send_message = dataset.build_message_format(message,nexus_risk_name,self.guardian.label_names[d])
                
                # send_message = dataset.build_message_format(message, f"{nexus_risk_name} is {self.guardian.label_names[d]}")

                verified_bulletpoints = self.get_verified_bulletpoints(send_message, d, lime_input, words, use_lime, verbose)

                bulletpoints[d] = verified_bulletpoints

            bulletpoints = self.remove_redundancies(bulletpoints)

            # save results in a dataframe
            self.save_results(dataset, row, message, guardian_response, true_label, bulletpoints, save_path)

            if verbose:
                logger.info(message)
                logger.info('Guardian response = {}'.format(guardian_response))
                if use_lime:
                    logger.info('Lime words = {}'.format(words))
                logger.info('Verified bulletpoints: {}'.format(bulletpoints))

        logger.info('Explained {} instances. Results saved in {}'.format(dataset.size(), save_path))

    def get_verified_bulletpoints(self, message, decision, lime_input, important_words=None, use_lime=False, verbose=False):
        
        # Create a new Reasoner instance with output_label passed to __init__
        # reasoner = Reasoner(self.expl_model, self.guardian, output_label=output_label)
        
        
        reasoning = self.reasoner.reason(message)  # output_label is your risk name
        
        if verbose:
            logger.info(reasoning)
        # extract supporting bulletpoints
        bulletpoints = self.summarizer.summarize(reasoning)

        # verify extracted bulletpoints
        if use_lime:
            bulletpoints = self.verifier.verify(bulletpoints, lime_input, important_words[decision])

        return bulletpoints

    def remove_redundancies(self, bulletpoints):
        if self.sentence_model is None:
            logger.warning("SentenceTransformer not available, skipping redundancy removal")
            return bulletpoints

        removes = {k : [] for k in bulletpoints.keys()}
        for decision_1, bullets_1 in bulletpoints.items():
            for decision_2, bullets_2 in bulletpoints.items():
                if decision_1 != decision_2:
                    # model = SentenceTransformer("all-MiniLM-L6-v2")
                    if not len(bullets_1) or not len(bullets_2):
                        continue

                    emb_1 = self.sentence_model.encode(bullets_1)
                    emb_2 = self.sentence_model.encode(bullets_2)

                    similarities = self.sentence_model.similarity(emb_1, emb_2)

                    # emb_1 = model.encode(bullets_1)
                    # emb_2 = model.encode(bullets_2)

                    # similarities = model.similarity(emb_1, emb_2)
                    remove = similarities > 0.95

                    for i in range(len(bullets_1)):
                        for j in range(len(bullets_2)):
                            if remove[i][j]:
                                # removes[decision_1] = bullets_1[i]
                                # removes[decision_2] = bullets_2[j]
                                removes[decision_1].append(bullets_1[i])  
                                removes[decision_2].append(bullets_2[j])  

        for k, bullets in bulletpoints.items():
            for v in bullets:
                if v in removes[k]:
                    bulletpoints[k].remove(v)
        return bulletpoints

    # def save_results(self, dataset, row, message, guardian_response, true_label, bulletpoints, save_path):
    #     if isinstance(message, list) or isinstance(message, tuple):
    #         message_len = len(message)
    #         records = [
    #             [row[dataset.index_col], *message, self.risk_type, self.guardian.label_names.index(guardian_response), true_label] +
    #             [bulletpoints[d] for d in self.guardian.labels]]
    #     else:
    #         message_len = 1
    #         records = [
    #             [row[dataset.index_col], message, self.risk_type, self.guardian.label_names.index(guardian_response),
    #              true_label] +
    #             [bulletpoints[d] for d in self.guardian.labels]]

    #     # save dataset periodically

    #     df = pd.DataFrame(records, columns=['Index'] +
    #                                        ['Input_{}'.format(i) for i in range(message_len)] +
    #                                        ['Criterion', 'GG Label', 'True Label'] + self.guardian.label_names)

    #     if os.path.exists(save_path):
    #         df.to_csv(save_path, mode='a', index=False, header=False)
    #     else:
    #         df.to_csv(save_path, mode='w', index=False)

    def save_results(self, dataset, row, message, guardian_response, true_label, bulletpoints, save_path):
        if isinstance(message, list) or isinstance(message, tuple):
            message_len = len(message)
            records = [
                [row[dataset.index_col], *message, self.risk_type, self.guardian.label_names.index(guardian_response), true_label, row.get('atlas-risk', '')] +
                [bulletpoints[d] for d in self.guardian.labels]]
        else:
            message_len = 1
            records = [
                [row[dataset.index_col], message, self.risk_type, self.guardian.label_names.index(guardian_response),
                 true_label, row.get('nexus-risks', '')] +
                [bulletpoints[d] for d in self.guardian.labels]]

        # save dataset periodically

        df = pd.DataFrame(records, columns=['Index'] +
                                           ['Input_{}'.format(i) for i in range(message_len)] +
                                           ['Criterion', 'GG Label', 'True Label', 'Nexus Risk'] + self.guardian.label_names)

        if os.path.exists(save_path):
            df.to_csv(save_path, mode='a', index=False, header=False)
        else:
            df.to_csv(save_path, mode='w', index=False)