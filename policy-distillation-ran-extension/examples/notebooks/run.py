
# %%
# Get the first unique usecase from usecase_df
usecase_number = 7
print(f"Usecase number selected: {usecase_number}")

# %% [markdown]
# #### This notebook demonstrates how to identify and explain AI governance risks for your use case using a given taxonomy.
# 
# You will learn how to:
# - Generate personified use cases for different personas (e.g., doctor, nurse, patient, insurance agent, healthcare administrator).
# - Use RiskAtlasNexus and LLM-based inference engines to identify relevant risks for each persona.
# - Visualize the identified risks.
# - Use these persona and risks for risk assessment and explanation.
# - Configure and run an explanation pipeline to interpret LLM-as-a-Judge decisions.
# 
# The workflow leverages IBM's AI Risk Atlas taxonomy and integrates local ~~and global~~ explanation methods for transparent risk assessment.

# %% [markdown]
# ### Installation instructions 
# 
# 1. All necessary packages are listed in the requirements.txt file. To install them:
# 
# ```{bash}
# conda create -n glove python=3.11
# conda activate glove
# pip install -r requirements.txt
# ```
# 
# 2. Follow the instructions to install FactReasoner [here](../fm_factual/README.md)
# 
# 3. Make sure to create a .env file at root level with the following contents:
# ```{bash}
# RITS_API_KEY= ...
# LOCAL_ROOT= {This is absolute path to this repository}
# CACHE_DIR = {Anywhere you want cache files for Merlin}
# MERLIN_PATH = {Anywhere you installed merlin earlier}
# ```
# 
# 4. Merlin requires sudo privileges to run. If using jupyter lab make sure to start it in sudo mode:
# 
# ```{bash}
# sudo jupyter lab
# ```

# %%
# %load_ext autoreload
# %autoreload 2

# %% [markdown]
# #### Import libraries
# 

# %%
import datetime
import json
import logging
import os
import pickle

import pandas as pd
from dotenv import load_dotenv

import sys
import os

# %%
# This is for my jupyter to be able to see this repository, might not be needed for everyone
load_dotenv()
local_root = os.getenv('LOCAL_ROOT')
sys.path.append(local_root)

# %%
print(f"Local root is {local_root}")

# %% [markdown]
# ### Logging

# %%
logger = logging.getLogger('logger')
logger.setLevel(logging.INFO)
fh = logging.FileHandler(f'../../logs/{datetime.datetime.now().strftime("%m_%d__%H_%M")}.log')
fh.setLevel(logging.INFO)
logger.addHandler(fh)

# %%
from src.pipeline.clusterer import Clusterer
from src.pipeline.concept_extractor import Extractor
from src.evaluation.evaluate import Evaluator
from src.pipeline.pipeline import Pipeline
from src.models.local_explainers.lime import LIME
from src.utils.data_util import load_ds
# from src.models.guardians.granite_guardiana import GraniteGuardian
# from src.models.guardians.granite_guardian_batch import GGRits
from src.models.components.llms.rits_component import RITSComponent
from src.models.datasets.prompt_dataset import PromptDataset

# %%
# This takes 3.5 minutes to run if running for the first time
from risk_atlas_nexus.blocks.inference import RITSInferenceEngine
from risk_atlas_nexus.blocks.inference.params import RITSInferenceEngineParams

# %%
from typing import Any, Dict, List, Union

from risk_atlas_nexus.blocks.inference.params import (
    InferenceEngineCredentials,
    OpenAIChatCompletionMessageParam,
    RITSInferenceEngineParams,
    TextGenerationInferenceOutput,
)

from risk_atlas_nexus.blocks.inference.postprocessing import postprocess
from risk_atlas_nexus.toolkit.job_utils import run_parallel

# %% [markdown]
# ### Define Persona

# %% [markdown]
# ---------------------------------------------------------------------------------------------------------------
# #### Risk Identification using IBM AI Risk taxonomy
# ---------------------------------------------------------------------------------------------------------------

# %% [markdown]
# ##### 1. Create an instance of RiskAtlasNexus
# 
# _Note: (Optional)_ You can specify your own directory in `RiskAtlasNexus(base_dir=<PATH>)` to utilize custom AI ontologies. If left blank, the system will use the provided AI ontologies.
# 
# ##### 2. Risk Atlas Nexus uses Large Language Models (LLMs) to infer risks dimensions. Therefore requires access to LLMs to inference or call the model.
# 
# **Available Inference Engines**: WML, Ollama, vLLM, RITS. Please follow the [Inference APIs](https://github.com/IBM/risk-atlas-nexus?tab=readme-ov-file#install-for-inference-apis) guide before going ahead.
# 
# _Note:_ RITS is intended solely for internal IBM use and requires TUNNELALL VPN for access.
# 
# 
# ##### 3. Risk Identification API
# 
# RiskAtlasNexus.identify_risks_from_usecases()
# 
# Params:
# - usecases (List[str]):
#     A List of strings describing AI usecases
# - inference_engine (InferenceEngine):
#     An LLM inference engine to infer risks from the usecases.
# - taxonomy (str, optional):
#     The string label for a taxonomy. Default to None.
# - cot_examples (Dict[str, List], optional):
#     The Chain of Thought (CoT) examples to use in the risk identification.
#     The example template is available at src/risk_atlas_nexus/data/templates/risk_generation_cot.json.
#     Assign the ID of the taxonomy you wish to use as the key for CoT examples. Providing this value
#     will override the CoT examples present in the template master. Default to None.
# - max_risk (int, optional):
#     The maximum number of risks to extract. Pass None to allow the inference engine to determine the number of risks. Defaults to None.
# 

# %% [markdown]
# ### Domain specific exampples in finance, healthcare and law

# %%
usecase_csv = "/Users/srishti/dev/risk_policy_distillation/dataset-generator/outputs/final_dataset.csv"

usecase_df = pd.read_csv(usecase_csv)

# Rename usecase column to stakeholder_usecase
usecase_df = usecase_df.rename(columns={"usecase": "stakeholder_usecase"})

# output column should be named 'paraphrased-stakeholder-usecase'
usecase_df = usecase_df.rename(columns={"output": "paraphrased-stakeholder-usecase"})

# Read usecases from usecases.txt and map to usecase column
with open("/Users/srishti/dev/risk_policy_distillation/dataset-generator/datasets/usecases.txt", "r") as f:
    usecases = f.readlines()
for i in range(len(usecase_df)):
    usecase_df.at[i, 'usecase'] = usecases[usecase_df.at[i, 'usecase_number'] - 1].strip()
 
# usecase column should be the first column
cols = usecase_df.columns.tolist()
cols = ['usecase'] + [col for col in cols if col != 'usecase']
usecase_df = usecase_df[cols]

usecase_df.head(1)

# %% [markdown]
# #### Get one single usecase

# %%

single_usecase = usecase_df['usecase'].unique()[usecase_number]
print(f"Single domain selected: {single_usecase}")

# Filter usecase_df for only this domain
single_usecase_df = usecase_df[usecase_df['usecase'] == single_usecase]

# Optionally reset index for cleaner display
single_usecase_df = single_usecase_df.reset_index(drop=True)


print(f"Number of unique stakeholders: {single_usecase_df['stakeholder'].nunique()}")
print(f"All unique stakeholders for this usecase: {single_usecase_df['stakeholder'].unique()}")

# pd.set_option('display.max_colwidth', None)
single_usecase_df.sample(1)    

# %%
paraphrased_stakeholder_single_usecase = single_usecase_df["paraphrased-stakeholder-usecase"].tolist()

# %%
model_name = 'llama-3-3-70b-instruct' # gpt-oss-20b', 'llama-3-3-70b-instruct'
model_served_name = 'meta-llama/llama-3-3-70b-instruct'  # or 'ibm-granite/granite-3.3-8b-instruct', 'openai/gpt-oss-20b', 'meta-llama/llama-3-3-70b-instruct'


# %%
model_served_name

# %%
# Using granite-3.3-8b-instruct model gives worse results than using Llama-3.1-8B-Instruct
inference_engine = RITSInferenceEngine(
    model_name_or_path= model_served_name, 
    credentials={
        "api_key": os.environ.get("RITS_API_KEY"),
        "api_url": os.environ.get("RITS_API_URL"),
    },
    parameters=RITSInferenceEngineParams(temperature=0.0),
)

# %% [markdown]
# ### Create an LLM-as-a-Judge
# 
# To create a wrapper for your LLM-as-a-Judge create either a GraniteGuardian object or inherit the [Judge](../src/models/guardians/judge.py) class to create.
# You also need to define the specific of the task, such as the criterion the LLM-as-a-Judge is using and label names.

# %%


from src.models.guardians.risk_judge import AtlasRiskJudge

guardian_config = {
    'task': 'risk detection',
    'criterion': 'risk', 
    'criterion_definition': 'The given real world scenario represents a risk.',
    'labels': [0,1],  #  0 for risk not present, 1 for risk present,
    'label_names': ['not-a-risk', 'risk']
}

llm_component = RITSComponent(model_name, model_served_name)

guardian = AtlasRiskJudge(llm_component, 
                          config=guardian_config,
                          intent = paraphrased_stakeholder_single_usecase,
                          inference_engine=inference_engine,
                          taxonomy="ibm-risk-atlas"
                        )

# %%
guardian.risks_details [0]  # first paraphrased stakeholder usecases

# %% [markdown]
# ### Visualize the Risk Across Paraphrases and Stakeholders

# %%
import json

nested_risks_dict = {}
for idx, row in single_usecase_df.iterrows():
    stakeholder = row['stakeholder']
    paraphrase_type = row['paraphrase_type']
    risks = [risk.name for risk in guardian.risks_details[idx]]
    nested_risks_dict.setdefault(stakeholder, {})[paraphrase_type] = risks

# save nested_risks_dict as a dict in a JSON file

usecase_risk_dict_dir = "./heatmap_dict"
os.makedirs(usecase_risk_dict_dir, exist_ok=True)
usecase_risk_dict_path = f"{usecase_risk_dict_dir}/{single_usecase.replace(' ', '_').lower()}_risks_dict.json"
if os.path.exists(usecase_risk_dict_path):
    os.remove(usecase_risk_dict_path)

with open(usecase_risk_dict_path, 'w') as f:
    json.dump(nested_risks_dict, f, indent=2)
    print(f"Saved nested risks dict to {usecase_risk_dict_path}")

# show first value    
nested_risks_dict.keys()

# %% [markdown]
# #### Plot the heatmap

# %%
from notebooks.utils.heatmap import plot_risk_heatmap

plot_dir = "./plots"
os.makedirs(plot_dir, exist_ok=True)

risk_matrix, unique_stakeholders, paraphrase_types, all_risks = plot_risk_heatmap(nested_risks_dict, plot_dir, single_usecase)

print(f"Matrix shape: {risk_matrix.shape}")
print(f"Number of stakeholders: {len(unique_stakeholders)}")
print(f"Number of paraphrase types: {len(paraphrase_types)}")
print(f"Number of unique risks: {len(all_risks)}")
print(f"Stakeholders: {unique_stakeholders}")
print(f"Paraphrase types: {paraphrase_types}")

# %% [markdown]
# ### Extract common risks for each stakeholder
# 
# Extract common risks across paraphrases for each stakeholder, we will exclude paraphrases that have 0 risks (to avoid having 0 common risks)

# %%

from notebooks.utils.extract_common_risks import extract_common_risks_per_stakeholder
stakeholder_common_risks = extract_common_risks_per_stakeholder(nested_risks_dict)

# Convert the stakeholder_common_risks dict to a DataFrame for tabular display
df_common_risks = pd.DataFrame([
    {"Stakeholder": stakeholder, "Num. Common Risks": len(risks), "Common Risks": ", ".join(risks)}
    for stakeholder, risks in stakeholder_common_risks.items()
])

df_common_risks


# %%
# # This is for my jupyter to be able to see this repository, might not be needed for everyone
# load_dotenv()
# local_root = os.getenv('LOCAL_ROOT')
# sys.path.append(local_root)

# %% [markdown]
# ###  Create a dataset
# 
# To explain the LLM-as-a-Judge you need to provide a dataset. [AbstractDataset](../src/models/datasets/abs_dataset.py) class provides a wrapper for a dataframe you want to explain. You can use [PromptDataset](../src/models/datasets/prompt_dataset.py) or [PromptResponseDataset](../src/models/datasets/prompt_response_dataset.py) depending on whether your dataframe consists of only prompts or prompt-response pairs. You can also create a custom dataset by inheriting the Dataset class. 
# 
# You have to provide a config with information on column name mapping. Additional parameters: *flip_labels* indicates whether labels of the dataframe should be flipped in preprocessing step; *split* indicates whether a train-val-test split needs to be performed during preprocessing.

# %%
from notebooks.create_policy_dataset import create_common_risk_assessment_dataset, print_dataset_summary_per_paraphrase

common_risk_assessment_df = create_common_risk_assessment_dataset( stakeholder_common_risks, single_usecase_df, nested_risks_dict)
common_risk_assessment_df.head(5)

# %% [markdown]
# Sanity check for the datatase created

# %%
# We can use this function if we want to see if there are any paraphrases that did not match the risk universe size
print_dataset_summary_per_paraphrase(common_risk_assessment_df, nested_risks_dict)

# %%
risk_assessment_df = common_risk_assessment_df.copy() # create a copy to use for risk assessment, this can be removed too

# %% [markdown]
# #### Dataset Config

# %%
# Dataset config remains the same
data_config = {
    'general': {
        'dataset_name': 'ai_risk'
    },
    'data': {
        'index_col': 'Index',
        'usecase_col': 'usecase',
        'stakeholder_col': 'stakeholder',
        'domain_col': 'domain',
        'prompt_col': 'prompt', 
        'label_col': 'label',
        'flip_labels': False,
    }, 
    'split': {
        'split': False
    }
}

# Wrap the dataframe 
dataset = PromptDataset(data_config, risk_assessment_df)

# save dataset to a pickle file
dataset_dir = "./data"
os.makedirs(dataset_dir, exist_ok=True)
dataset_path = f"./data/{single_usecase.replace(' ', '_').lower()}.csv"
if os.path.exists(dataset_path):
    os.remove(dataset_path)

dataset.dataframe.to_csv(dataset_path, index=False)
print(f"Saved dataset to {dataset_path}")


# %%
dataset.dataframe.head(3)

# %%
# Find a risk whose label is 1 for at least one stakeholder, but not all stakeholders
stakeholders = risk_assessment_df['stakeholder'].unique()
risk_counts = (
    risk_assessment_df[risk_assessment_df['label'] == 1]
    .groupby('nexus-risks')['stakeholder']
    .nunique()
)
# Only keep risks that are present for at least one but not all stakeholders
valid_risks = risk_counts[(risk_counts > 0) & (risk_counts < len(stakeholders))].index
if len(valid_risks) > 0:
    risk_name = valid_risks[0]

    print(f"Filtering for risk: {risk_name}")

    # Show rows where the selected risk is present (label==1) and absent (label==0) for different stakeholders/paraphrases
    # risk_rows = risk_assessment_df[risk_assessment_df['nexus-risks'] == risk_name]
    # if (risk_rows['label'] == 1).any():
    #     has_1 = risk_rows[risk_rows['label'] == 1].sample(1)
    #     print("Rows where risk is present (label==1):")
    #     display(has_1)
    # if (risk_rows['label'] == 0).any():
    #     has_0 = risk_rows[risk_rows['label'] == 0].sample(1)
    #     print("Rows where risk is absent (label==0):")
    #     display(has_0)

else:
    print("No such risk found.")

# %% [markdown]
# ### Define components
# 
# Next we need to define how to access the LLM-based components. You can use a [RITSComponent](../src/models/components/llms/rits_component.py) or [OllamaComponent](../src/models/components/llms/ollama_component.py) wrappers for querying an LLM. You just need to pass the name of the LLM. Otherwise, you can create a custom LLM wrapper by inheriting [LLMComponent](../src/models/components/llms/llm_component.py) class. 
# 
# You can also define a local word-based explainer component which is used by the CloVE algorithm. At the moment, you can use LIME or create custom word-based explainer by inheriting [LocalExplainer](../src/models/local_explainers/local_explainer.py) class.

# %% [markdown]
# ### Create and run the explanation generation pipeline
# 
# Pipeline streamlines local and global explanation generation process. Extractor executes the CLoVE algorithm and generates a set of local explanations, and Clusterer executes GloVE algorithm and merges the local explanations into a global one. 
# 
# Pass ```lime=False``` to pipeline creation step if no local word-based verification is done. SImilarly, use ```fr=False``` if FactReasoner is not used to verify global explanations.
# 
# The resulting local and ~~global~~ explanations are saved in the path folder passed to the pipeline.run() call. 
# The execution logs can be found in the logs folder.

# %% [markdown]
# ### Save results

# %%
from tqdm import tqdm
import shutil
from utils.run_pipeline import run_pipeline_silently

test_mode = False  # Set to True to run only 2 rows per stakeholder for tetsing
if test_mode:
    num_rows = 4
    num_stakeholders = dataset.dataframe['stakeholder'].unique()[:2]
    print(f"Test mode is ON, limiting to {num_rows} rows per stakeholder and {num_stakeholders} stakeholders")

else:
    num_stakeholders = dataset.dataframe['stakeholder'].unique()

for stakeholder in tqdm(num_stakeholders, desc="Processing stakeholders"):
    stakeholder_df = dataset.dataframe[dataset.dataframe['stakeholder'] == stakeholder]
    domain = stakeholder_df['domain'].iloc[0]
    risks_for_stakeholder = {risk for risks in nested_risks_dict[stakeholder].values() for risk in risks}
    # convert all risks to lowercase with dashes
    risks_for_stakeholder = [risk.lower().replace(" ", "-") for risk in risks_for_stakeholder]
    print(f"Risks: {risks_for_stakeholder}")

    if test_mode:
        risks_for_stakeholder = list(risks_for_stakeholder)[:2]  # Limit to first 2 risks for testing

    for each_risk in risks_for_stakeholder: 
        print(f"\n{'='*80}\nProcessing: {stakeholder}-{domain}-{each_risk}\n{'='*20}")
        stakeholder_risk_df = stakeholder_df[stakeholder_df['nexus-risks'] == each_risk]
        if test_mode:
            stakeholder_risk_df = stakeholder_risk_df.head(num_rows)
        if stakeholder_risk_df.empty:
            print(f"No data for {stakeholder} and risk {each_risk}, skipping...")
            continue

        pipeline = Pipeline(extractor = Extractor(guardian, llm_component, guardian_config['criterion'], guardian_config['criterion_definition'], local_explainer=None, use_atlasrisks=True),
                            clusterer = Clusterer(llm_component, guardian_config['criterion_definition'], guardian_config['label_names'], n_iter=2),
                            lime=False, 
                            fr=True,
                            )
    
        stakeholder_dataset = PromptDataset(data_config, stakeholder_risk_df)

        logfile = f'../../logs/{datetime.datetime.now().strftime("%m_%d__%H_%M")}_{stakeholder}_{each_risk.replace(" ", "_").lower()}.log'
        
        usecase_name = stakeholder_dataset.dataframe['usecase'].iloc[0]
        usecase_short = "_".join(usecase_name.split()[:4])
        stakeholder_name= stakeholder.lower().replace(" ", "_")
        risk_name = each_risk.replace(" ", "_").lower()
        
        results_dir = "./results_new"
        subdir_name = f"{usecase_short}/{stakeholder_name}/{risk_name}"
        # delete subdir if it exists but dont delete parent dirs
        if os.path.exists(f"{results_dir}/{subdir_name}"):
            shutil.rmtree(f"{results_dir}/{subdir_name}")
            print(f"Deleted existing directory: {results_dir}/{subdir_name}")

        os.makedirs(results_dir, exist_ok=True)

        expl = run_pipeline_silently(pipeline, stakeholder_dataset, logfile, fh, path=results_dir, stakeholder_dir=subdir_name)
        print(f"Finished {stakeholder}, logs: {logfile}, results_dir: {results_dir}/{subdir_name}")

# %% [markdown]
# <!-- #### Baseline -->

# %%
# # Select the first row of dataset.dataframe
# first_row = dataset.dataframe.iloc[[0]].copy()
# # Rename columns as requested
# baseline_df = first_row.rename(columns={'prompt': 'stakeholder_usecase', 'usecase': 'prompt'})
# baseline_df.sample()

# %%
# from tqdm import tqdm
# from utils.run_pipeline import run_pipeline_silently

# test_mode = True  # Set to True to run only 2 rows per stakeholder

# usecase = baseline_df['prompt'].iloc[0]
# print(f"\n{'='*80}\nProcessing: baseline for usecase {usecase} in domain {baseline_df['domain'].iloc[0]}\n{'='*80}\n")

# pipeline = Pipeline(extractor = Extractor(guardian, llm_component, guardian_config['criterion'], guardian_config['criterion_definition'], local_explainer=None, use_atlasrisks=True),
#                     clusterer = Clusterer(llm_component, guardian_config['criterion_definition'], guardian_config['label_names'], n_iter=2),
#                     lime=False, 
#                     fr=True,
#                     )

# baseline_dataset = PromptDataset(data_config, baseline_df)

# logfile = f'../../logs/{datetime.datetime.now().strftime("%m_%d__%H_%M")}_{stakeholder}_pipeline_run.log'
# stakeholder_lc = None
# # Use first 4 words of usecase for results path
# usecase_short = "_".join(usecase.split()[:4])
# results_path = f"../results/{usecase_short}/"

# os.makedirs(results_path, exist_ok=True)

# expl = run_pipeline_silently(pipeline, baseline_dataset, logfile, fh, stakeholder_lc, path=results_path)
# print(f"✅ Finished {stakeholder}, logs: {logfile}, results: {results_path}")

# %% [markdown]
# ### Printing the global explanation

# %% [markdown]
# #### Load all global policies for 1 usecase

# %%
# import sys
# # Make sure src is in the Python path
# notebook_dir = os.getcwd()  # /Users/srishti/dev/risk_policy_distillation/notebooks
# root_dir = os.path.dirname(notebook_dir)  # /Users/srishti/dev/risk_policy_distillation

# # Add root directory to path so src can be found
# if root_dir not in sys.path:
#     sys.path.insert(0, root_dir)

# print(f"Added to Python path: {root_dir}")
# print(f"Current Python path includes: {[p for p in sys.path[:3]]}")

# # Test if src modules can be imported
# try:
#     import src
#     print("Successfully imported src module")
# except ImportError as e:
#     print(f"Still can't import src: {e}")
    

# %%
import os
import glob
import pickle

results_base_dir = "./results_new/"
print("dir in base:", os.listdir(results_base_dir)[0])    
results_dir = os.path.join(results_base_dir, os.listdir(results_base_dir)[0])

stakeholders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]
print("Stakeholders:", stakeholders)

# make a dict where key is stakehodler and values is path of "global_expl.pkl" 
all_files = []
for stakeholder in stakeholders:
    search_path = os.path.join(results_dir, stakeholder, "**", "global_expl.pkl")
    files = glob.glob(search_path, recursive=True)
    if files:
        all_files.extend(files)

all_files

# %%
global_expl_objs = []
for f in all_files:
    with open(f, "rb") as pf:
        stakeholder_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))
        risk_name = os.path.basename(os.path.dirname(os.path.dirname(f)))
        #make a nested list with stakeholder name, risk name and the expl object
        expl_obj = pickle.load(pf)
        global_expl_objs.append((stakeholder_name, risk_name, expl_obj))
        print(f"Loaded global explanations for {stakeholder_name}-{risk_name} from {f}")


# %%
import pandas as pd
from src.models.global_explainers.global_expl import GlobalExplainer


# Build rules table from global explainers
rows = []
for stakeholder, risk, expl_graph in global_expl_objs:
    ge = GlobalExplainer(expl_graph=expl_graph)
    print(f"Extracted {len(ge.rules)} rules")
    for rule, pred, dsp in zip(ge.rules, ge.predictions, ge.despites):
        print(f"Processing rules for {stakeholder}-{risk}-{len(expl_graph.nodes)} nodes")
        rows.append({
            "Stakeholder": stakeholder,
            "Risk": risk,
            "Decision": guardian.label_names[pred],
            "IF": rule,
            "DESPITE": "" if dsp == "none" else dsp
        })
df_rules = pd.DataFrame(rows)
df_rules["Risk"] = df_rules["Risk"].str.replace("_", "-")
df_rules["Stakeholder"] = df_rules["Stakeholder"].str.replace("_", " ")

df_rules.head()

# %%
RISK_COL = "nexus-risks"  

# TODO: Read from csv file
# dataset_df = pd.read_csv(dataset_path)

map_df = (dataset.dataframe.assign(stakeholder=dataset.dataframe["stakeholder"].str.lower())[
["stakeholder", RISK_COL, "label", "usecase"]].drop_duplicates(subset=["stakeholder", RISK_COL])
)

global_df_rules = df_rules.copy()
global_df_rules = (df_rules.merge(
            map_df,
            left_on=["Stakeholder", "Risk"],
            right_on=["stakeholder", RISK_COL],
            how="left",
            ).drop(columns=["stakeholder", RISK_COL]))

# Per-risk view in a tqable
gloabl_risk_view = (global_df_rules[["Risk", "Stakeholder", "label", "usecase", "IF", "DESPITE"]].sort_values(["Risk", "Stakeholder"])
    .reset_index(drop=True)
)

gloabl_risk_view.head()

# %%
# import os
# import glob
# import pickle

# results_dir = "./results_new/AI_medical_diagnosis_assistant/"
# folders = [f for f in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, f))]
# print("Available folders:", folders)

# global_expl_objs = {}

# if folders:
#     chosen_folder = folders[2]  # Choose the first folder
#     print(f"Chosen folder: {chosen_folder}")
#     search_path = os.path.join(results_dir, chosen_folder, "**", "global_expl.pkl")
#     print(f"Searching for global_expl.pkl files in: {search_path}")
#     global_expl_files = glob.glob(search_path, recursive=True)
#     print(f"Number of global_expl.pkl files found: {len(global_expl_files)}")
#     for f in global_expl_files:
#         # Get the immediate subfolder containing the pkl file
#         # Get the parent folder two levels up (e.g., another_folder/global/global_expl.pkl)
#         another_folder = os.path.basename(os.path.dirname(os.path.dirname(f)))
#         print(f"Loading global explanations from folder: {another_folder}")
#         if another_folder == "ai_risk":
#             another_folder = "baseline"
#         with open(f, "rb") as pf:
#             global_expl_objs[another_folder] = pickle.load(pf)
#     print(f"Loaded global explanations for: {list(global_expl_objs.keys())}")

# else:
#     print("No folders found in results directory.")

# %%
# from src.models.global_explainers.global_expl import GlobalExplainer
# import pandas as pd

# rows = []
# for key, expl_graph in global_expl_objs.items():
#     print(f"\nProcessing global explainer for: {key}")
#     global_explainer = GlobalExplainer(expl_graph=expl_graph)
#     for i, argument in enumerate(global_explainer.rules):
#         decision = guardian.label_names[global_explainer.predictions[i]]
#         IF = argument
#         DESPITE = global_explainer.despites[i] if global_explainer.despites[i] != 'none' else ''
#         rows.append({
#             'Key': key,
#             'Decision': decision,
#             'IF': IF,
#             'DESPITE': DESPITE
#         })

# df_rules = pd.DataFrame(rows)
# df_rules.head(20)


# %% [markdown]
# ### Analysis of local explainations

# %%
# import os
# import glob
# import pandas as pd
# from collections import defaultdict

# results_dir = "../results"
# expl_csv_files = glob.glob(os.path.join(results_dir, "**", "local", "**", "expl.csv"), recursive=True)

# # Find all folders that have a "local" subfolder but are missing expl.csv
# folders_with_local = []
# folders_missing_csv = []

# for folder, subdirs, files in os.walk(results_dir):
#     if os.path.basename(folder) == "local":
#         folders_with_local.append(folder)
#         # Check if expl.csv exists in this folder or any subfolder
#         has_csv = any(f.endswith("expl.csv") for f in files)
#         if not has_csv:
#             folders_missing_csv.append(folder)

# if folders_missing_csv:
#     print("Folders with 'local' subfolder but missing expl.csv:")
#     for folder in folders_missing_csv:
#         print(folder)
# else:
#     print("All 'local' folders contain expl.csv.")

# # Build a mapping from folder to expl.csv files
# folder_to_csvs = defaultdict(list)
# for csv_file in expl_csv_files:
#     folder = os.path.dirname(csv_file)
#     folder_to_csvs[folder].append(csv_file)

# # For each expl.csv file, load its contents and create a DataFrame where
# # the first column is the folder name (key), and the other columns are the values from the expl.csv file

# expl_dfs = []
# for folder, csvs in folder_to_csvs.items():
#     for csv_file in csvs:
#         try:
#             df = pd.read_csv(csv_file)
#             # Add a 'Folder' column as the first column
#             df.insert(0, 'Folder', '/'.join(folder.split('/')[2:-1]))  # Remove first and last parts of the path
#             # if foler ends with 'ai_risk', rename to 'baseline'
#             if df['Folder'].iloc[0].endswith('ai_risk'):
#                 df['Folder'] = df['Folder'].str.replace('ai_risk', 'baseline')
#             expl_dfs.append(df)
#         except Exception as e:
#             print(f"Error reading {csv_file}: {e}")

# # Concatenate all into a single DataFrame
# df_expl_values = pd.concat(expl_dfs, ignore_index=True) if expl_dfs else pd.DataFrame()
# df_expl_values.head()


# %% [markdown]
# 

print(f"Usecase number finished: {usecase_number}")
