from memory_layer import LLMController, AgenticMemorySystem
import os
import json
import argparse
from typing import List, Dict, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from openai import OpenAI
from load_dataset import QA, Turn, Session, Conversation
import nltk
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import pytorch_cos_sim
import statistics
from collections import defaultdict
import pickle
import random
from tqdm import tqdm
from datetime import datetime
import time

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('wordnet')

# Initialize SentenceTransformer model (this will be reused)
try:
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Successfully loaded SentenceTransformer model")
except Exception as e:
    print(f"Warning: Could not load SentenceTransformer model: {e}")
    print("This may be due to network connectivity issues. The script will continue but some features may not work properly.")
    sentence_model = None

class advancedMemAgent:
    def __init__(self, model, backend, retrieve_k, temperature_c5):
        self.memory_system = AgenticMemorySystem(
            model_name='all-MiniLM-L6-v2',
            llm_backend=backend,
            llm_model=model
        )
        self.retriever_llm = LLMController(backend=backend, model=model, api_key=None)
        self.retrieve_k = retrieve_k
        self.temperature_c5 = temperature_c5

    def add_memory(self, content, time=None):
        self.memory_system.add_note(content, time=time)

    def retrieve_memory(self, content, k=10):
        return self.memory_system.find_related_memories_raw(content, k=k)
    
    def retrieve_memory_llm(self, memories_text, query):
        prompt = f"""Given the following conversation memories and a question, select the most relevant parts of the conversation that would help answer the question. Include the date/time if available.

                Conversation memories:
                {memories_text}

                Question: {query}

                Return only the relevant parts of the conversation that would help answer this specific question. Format your response as a JSON object with a "relevant_parts" field containing the selected text. 
                If no parts are relevant, do not do any things just return the input.

                Example response format:
                {{"relevant_parts": "2024-01-01: Speaker A said something relevant..."}}"""
            
            # Get LLM response
        response = self.retriever_llm.llm.get_completion(prompt,response_format={"type": "json_schema", "json_schema": {
                            "name": "response",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "relevant_parts": {
                                        "type": "string",
                                    }
                                },
                                "required": ["relevant_parts"],
                                "additionalProperties": False
                            },
                            "strict": True
                        }})
        # print("response:{}".format(response))
        return response
    
    def generate_query_llm(self, question):
        prompt = f"""Given the following question, generate several keywords, using 'cosmos' as the separator.

                Question: {question}

                Format your response as a JSON object with a "keywords" field containing the selected text. 

                Example response format:
                {{"keywords": "keyword1, keyword2, keyword3"}}"""
            
            # Get LLM response
        response = self.retriever_llm.llm.get_completion(prompt,response_format={"type": "json_schema", "json_schema": {
                            "name": "response",
                            "schema": {
                                "type": "object",
                                "properties": {
                                    "keywords": {
                                        "type": "string",
                                    }
                                },
                                "required": ["keywords"],
                                "additionalProperties": False
                            },
                            "strict": True
                        }})
        try:
            response = json.loads(response)["keywords"]
        except:
            response = response.strip()
        return response

    def answer_question(self, question: str, category: str, answer: str) -> str:
        """Generate answer for a question given the conversation context."""
        
        # 记录关键词生成时间
        retrieve_start_time = time.time()
        keywords = self.generate_query_llm(question)
        context = self.retrieve_memory(keywords,k=self.retrieve_k)
        retrieval_time = time.time() - retrieve_start_time
        
        context_token_count = len(nltk.word_tokenize(context)) if context else 0

        user_prompt = f"""Context: {context}

                Question: {question}

                Answer the question based only on the information provided in the context above."""
        temperature = 0.7

        # changes are made here. in the lme_oracle dataset, there're no "abstention" questions, corresponding to "adversarial(category 5)" in locomo. 
        # therefore, the prompt for category 5 is deleted. Other prompts keep the same.
        if category == "multi-session":
            user_prompt = f"""
                            Based on the context: {context}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.
                            Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.   

                            Question: {question} Short answer:
                            """
        elif category == "temporal-reasoning":
            user_prompt = f"""
                            Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {question} Short answer:
                            """
        else:
            user_prompt = f"""Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.

                            Question: {question} Short answer:
                            """
        
        # 记录生成回答时间
        generation_start_time = time.time()
        response = self.memory_system.llm_controller.llm.get_completion(
            user_prompt,response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "answer": {
                                    "type": "string",
                                }
                            },
                            "required": ["answer"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }},temperature=temperature
        )
        response_time = time.time() - generation_start_time
        
        timing_info = {
            'context_token_count': context_token_count,
            'retrieval_time': retrieval_time,
            'response_time': response_time,
        }
        
        return response, user_prompt, context, timing_info  


def evaluate_dataset(dataset_path: str, model: str, output_path: Optional[str] = None, ratio: float = 1.0, backend: str = "openai", temperature_c5: float = 0.5, retrieve_k: int = 10):
    """Evaluate the agent on the LoComo dataset.
    
    Args:
        dataset_path: Path to the dataset file
        model: Name of the model to use
        output_path: Path to save results
        ratio: Ratio of dataset to evaluate
    """
    time_start = time.time()
    print(f"Loading dataset from {dataset_path}")
    
    # Load dataset
    with open(dataset_path, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"Loaded {len(samples)} samples")
    
    # Select subset of samples based on ratio
    if ratio < 1.0:
        num_samples = max(1, int(len(samples) * ratio))
        samples = samples[:num_samples]
        print(f"Using {num_samples} samples ({ratio*100:.1f}% of dataset)")
    
    # Store results
    results = []
    total_questions = 0
    category_counts = defaultdict(int)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('[\n')
    
    # Evaluate each sample
    i = 0
    error_num = 0
    memories_dir = os.path.join(os.path.dirname(__file__), "lme_cached_memories_advanced_{}_{}".format(backend, model))
    os.makedirs(memories_dir, exist_ok=True)
    allow_categories = {"single-session-preference",
                        "single-session-user",
                        "single-session-assistant",
                        "knowledge-update",
                        "multi-session",
                        "temporal-reasoning"}
    for sample_idx, sample in enumerate(samples):
        agent = advancedMemAgent(model, backend, retrieve_k, temperature_c5)
        # Create memory cache filename based on sample and session indices
        memory_cache_file = os.path.join(
            memories_dir,
            f"memory_cache_sample_{sample_idx}.pkl"
        )
        retriever_cache_file = os.path.join(
            memories_dir,
            f"retriever_cache_sample_{sample_idx}.pkl"
        )
        retriever_cache_embeddings_file = os.path.join(
            memories_dir,
            f"retriever_cache_embeddings_sample_{sample_idx}.npy"
        )

        processing_start_time = time.time()
        # Check if cached memories exist
        if os.path.exists(memory_cache_file):
            print(f"Loading cached memories for sample {sample_idx}")
            with open(memory_cache_file, 'rb') as f:
                cached_memories = pickle.load(f)
            # Restore memories to agent
            agent.memory_system.memories = cached_memories
            if os.path.exists(retriever_cache_file):
                agent.memory_system.retriever = agent.memory_system.retriever.load(retriever_cache_file,retriever_cache_embeddings_file)
            else:
                print(f"No retriever cache found at {retriever_cache_file}, loading from memory")
                agent.memory_system.retriever = agent.memory_system.retriever.load_from_local_memory(cached_memories, 'all-MiniLM-L6-v2')
            print(agent.memory_system.retriever.corpus)
            print(f"Successfully loaded {len(cached_memories)} memories")
        else:
            print(f"No cached memories found for sample {sample_idx}. Creating new memories.")
            cached_memories = None

            # For LME dataset, we need to create memories from haystack_sessions data
            if "haystack_sessions" in sample:
                for session in sample["haystack_sessions"]:
                    if isinstance(session, list):
                        for turn in session:
                            role = turn.get('role', 'unknown')
                            content = turn.get('content', '')
                            conversation_tmp = f"{role}: {content}"
                            agent.add_memory(conversation_tmp, time=None)

            memories_to_cache = agent.memory_system.memories
            with open(memory_cache_file, 'wb') as f:
                pickle.dump(memories_to_cache, f)
            agent.memory_system.retriever.save(retriever_cache_file,retriever_cache_embeddings_file)
            print(f"\nSuccessfully cached {len(memories_to_cache)} memories")
 
        print(f"\nProcessing sample {sample_idx + 1}/{len(samples)}")
        processing_time = time.time() - processing_start_time
        
        category = sample.get("question_type", "")
        question = sample.get("question", "")
        answer = sample.get("answer", "")
        if category in allow_categories:
            total_questions += 1
            category_counts[category] += 1
            
            # Generate prediction
            prediction, user_prompt, context, timing_info = agent.answer_question(question,category,answer)
            try:
                prediction = json.loads(prediction)["answer"]
            except:    
                prediction = prediction
                print(f"Failed to parse prediction as JSON: {prediction}")
                error_num += 1
                
            # Log results
            print(f"\nQuestion {total_questions}: {question}")
            print(f"Prediction: {prediction}")
            print(f"Reference: {answer}")

            total_processing_time = time.time() - time_start
            # Store individual result
            result = {
                "question_id": sample.get("question_id", ""),
                "question": question,
                "system_answer": prediction,
                "original_answer": answer,
                "category": category,
                "question_date": sample.get("question_date", ""),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "total_processing_time": total_processing_time,
                "processing_time": processing_time,
                "retrieval_time": timing_info['retrieval_time'],
                "response_time": timing_info['response_time'],
                "context_token": timing_info['context_token_count'],
            }
            results.append(result)
            
            # Immediately save result to file
            if output_path:
                with open(output_path, 'a', encoding='utf-8') as f:
                    # Add comma if not the first result
                    if total_questions > 1:
                        f.write(',\n')
                    f.write('  ')
                    json.dump(result, f, ensure_ascii=False, indent=2)
            
            if total_questions % 10 == 0:
                print(f"Processed {total_questions} questions")
    
    # Close JSON array in output file
    if output_path:
        with open(output_path, 'a', encoding='utf-8') as f:
            f.write('\n]')
        print(f"Results saved to {output_path}")
    
    # Log summary
    print("\nEvaluation Summary:")
    print(f"Total questions evaluated: {total_questions}")
    print(f"Error number: {error_num}")
    print("\nCategory Distribution:")
    for category, count in sorted(category_counts.items()):
        print(f"Category {category}: {count} questions ({count/total_questions*100:.1f}%)")
    
    return

def main():
    parser = argparse.ArgumentParser(description="Evaluate text-only agent on LoComo dataset")
    parser.add_argument("--dataset", type=str, default="data/longmemeval_oracle.json",
                      help="Path to the dataset file")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                      help="OpenAI model to use")
    parser.add_argument("--output", type=str, default=None,
                      help="Path to save evaluation results")
    parser.add_argument("--ratio", type=float, default=1.0,
                      help="Ratio of dataset to evaluate (0.0 to 1.0)")
    parser.add_argument("--backend", type=str, default="openai",
                      help="Backend to use (openai or ollama)")
    parser.add_argument("--temperature_c5", type=float, default=0.5,
                      help="Temperature for the model")
    parser.add_argument("--retrieve_k", type=int, default=10,
                      help="Retrieve k")
    args = parser.parse_args()
    
    if args.ratio <= 0.0 or args.ratio > 1.0:
        raise ValueError("Ratio must be between 0.0 and 1.0")
    
    # Convert relative path to absolute path
    dataset_path = os.path.join(os.path.dirname(__file__), args.dataset)
    output_path = "results/lme_results.json"

    evaluate_dataset(dataset_path, args.model, output_path, args.ratio, args.backend, args.temperature_c5, args.retrieve_k)

if __name__ == "__main__":
    main()