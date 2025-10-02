"""Sephora Intelligent Ingredient Search Application.

This Streamlit application provides an intelligent search system for Sephora products
based on ingredients, concepts, and characteristics. It uses OpenAI embeddings for
semantic search and Milvus vector database for efficient similarity matching.

Key Features:
- Smart Search with AI-enhanced concept expansion
- Exact ingredient matching mode
- Interactive visualizations of search results
- Category and brand filtering
- Hybrid search combining semantic and keyword matching
"""

import os
import re
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import Collection, connections

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Load environment variables from .env file
load_dotenv()

# =================== Configuration ===================


def get_api_key() -> str:
    """Get OpenAI API key from environment variable or Streamlit secrets.

    Returns:
        str: The API key

    Raises:
        ValueError: If no API key is found
    """
    # Try to get from environment variable first
    api_key = os.getenv("OPENAI_API_KEY")

    # Try Streamlit secrets as fallback
    if not api_key and hasattr(st, "secrets") and "OPENAI_API_KEY" in st.secrets:
        api_key = st.secrets["OPENAI_API_KEY"]

    if not api_key:
        raise ValueError(
            "OpenAI API key not found. Please set OPENAI_API_KEY in .env file "
            "or Streamlit secrets."
        )

    return api_key


# =================== Data Models and Type Definitions ===================


@dataclass
class SearchResult:
    """Data class representing a single search result.

    This class encapsulates all the information about a product found in search,
    including its metadata, scores, and match quality indicators.

    Attributes:
        product_id: Unique identifier for the product
        product_name: Display name of the product
        brand_name: Brand/manufacturer name
        category: Product category (Skincare, Makeup, Fragrance, etc.)
        ingredients: Comma-separated list of product ingredients
        similarity_score: Vector similarity score from semantic search (0-1)
        relevance_score: LLM-judged relevance score (0-1)
        matched_ingredients: List of ingredients that matched the search query
        match_type: Type of match (semantic, keyword, expanded_semantic, exact_ingredient)
        match_quality: Quality level of match (exact, partial, related)
        final_score: Unified score combining all scoring factors for final ranking
    """

    product_id: str
    product_name: str
    brand_name: str
    category: str
    ingredients: str
    similarity_score: float
    relevance_score: float = 0.0
    matched_ingredients: Optional[List[str]] = field(default_factory=list)
    match_type: str = "semantic"
    match_quality: str = "related"
    final_score: float = 0.0


# =================== Main Search System Class ===================


class IntelligentIngredientSearch:
    """Intelligent Ingredient Search System with hybrid search capabilities.

    This class implements a sophisticated search system that combines:
    1. Semantic search using OpenAI embeddings
    2. Keyword-based exact matching
    3. Concept expansion using predefined mappings and LLM
    4. Intelligent relevance scoring and reranking

    The system is designed specifically for cosmetic product search, understanding
    concepts like "vitamin C" expanding to "ascorbic acid", "smokey" to scent
    ingredients, etc.
    """

    def __init__(
        self, api_key: Optional[str] = None, db_path: Optional[str] = None
    ) -> None:
        """Initialize the search system.

        Args:
            api_key: OpenAI API key for embeddings and LLM calls.
                    Falls back to environment variable if not provided.
            db_path: Path to Milvus database file. Auto-detects if not provided.

        Raises:
            ValueError: If API key cannot be found
            Exception: If database is locked by another process or connection fails
        """
        # Initialize OpenAI client with API key
        if not api_key:
            api_key = get_api_key()

        self.openai_client = OpenAI(api_key=api_key)

        # Initialize Milvus vector database connection
        # Milvus is used for efficient similarity search on product embeddings
        import os as os_module

        if db_path is None:
            # Try to read the most recent database path from tracking file
            try:
                with open("data/current_db_path.txt", "r") as f:
                    db_path = f.read().strip()
                    # If path is relative, make it absolute
                    if not os_module.path.isabs(db_path):
                        # Get the absolute path from current directory
                        db_path = os_module.path.join(os_module.getcwd(), db_path)
            except FileNotFoundError:
                # Fallback to default database path if tracking file doesn't exist
                # Use absolute path
                db_path = os_module.path.join(os_module.getcwd(), "data", "sephora_1759252651.db")

            # Check if database file exists
            if not os_module.path.exists(db_path):
                # Try other known database files
                possible_dbs = [
                    "data/sephora_1759286313.db",
                    "data/sephora_1759286099.db",
                    "data/sephora_1759252651.db"
                ]
                for possible_db in possible_dbs:
                    full_path = os_module.path.join(os_module.getcwd(), possible_db)
                    if os_module.path.exists(full_path):
                        db_path = full_path
                        break
                else:
                    raise FileNotFoundError(
                        f"No valid database file found. Tried: {db_path} and {possible_dbs}. "
                        "Please run the setup cells in search.ipynb to create the database."
                    )

        # Clean up any existing connections to prevent conflicts
        try:
            connections.disconnect("default")
            connections.remove_connection("default")
        except Exception:
            pass  # Ignore errors if no existing connection

        # Small delay to ensure proper cleanup
        time.sleep(0.5)

        # Establish new connection to Milvus database
        try:
            # For Milvus Lite, the URI should be the file path
            connections.connect(
                alias="default",
                uri=db_path  # Local file path for Milvus Lite
            )
        except Exception as e:
            # Provide helpful error message for common issues
            error_msg = str(e)
            if "opened by another program" in error_msg or "lock" in error_msg.lower():
                # Check for lock files
                lock_files = []
                data_dir = os_module.path.join(os_module.getcwd(), "data")
                if os_module.path.exists(data_dir):
                    for f in os_module.listdir(data_dir):
                        if f.endswith(".lock"):
                            lock_files.append(f)

                lock_msg = ""
                if lock_files:
                    lock_msg = f"\nFound lock files: {lock_files}. You may need to remove them."

                raise Exception(
                    f"⚠️ Database is locked by another process. {lock_msg}"
                    "\nPlease close any Jupyter notebooks or Python scripts using the database. "
                    "\nTip: Check if search.ipynb is running and restart its kernel if needed."
                ) from e
            elif "Open local milvus failed" in error_msg:
                raise Exception(
                    f"⚠️ Failed to open Milvus database at: {db_path}\n"
                    "\nPossible solutions:\n"
                    "1. Ensure the database file exists and is not corrupted\n"
                    "2. Check if any .lock files exist in the data directory and remove them\n"
                    "3. Try running the setup cells in search.ipynb to recreate the database\n"
                    f"\nOriginal error: {error_msg}"
                ) from e
            else:
                raise Exception(
                    f"Failed to connect to Milvus database: {error_msg}\n"
                    f"Database path: {db_path}"
                ) from e

        # Load the product collection from Milvus
        self.collection = Collection("sephora_products")
        self.collection.load()

        # Initialize caching systems to improve performance
        # These caches store results to avoid redundant API calls and computations
        self.query_cache: Dict[str, List[SearchResult]] = {}
        self.judgment_cache: Dict[str, bool] = {}
        self.concept_expansion_cache: Dict[str, List[str]] = {}

        # Search configuration parameters
        # These control various aspects of the search behavior
        self.config: Dict[str, Union[float, int]] = {
            "initial_recall_size": 500,  # Initial number of candidates to retrieve
            "max_recall_size": 2000,  # Maximum candidates for expanded search
            "batch_size": 10,  # Number of products to verify in each LLM batch
            "semantic_threshold": 0.45,  # Minimum similarity for semantic matches
            "keyword_threshold": 0.3,  # Minimum score for keyword matches
            "direct_match_threshold": 0.85,  # Score above which no verification needed
            "max_concurrent_api_calls": 3,  # Parallel API call limit
            "abstract_concept_threshold": 0.35,  # Threshold for abstract concepts
        }

        # Initialize concept mappings
        self._init_concept_mappings()

    def _init_concept_mappings(self) -> None:
        """Initialize predefined concept mappings and compound terms."""
        # Predefined concept mappings for common search terms
        # These mappings help expand abstract concepts to specific ingredients
        self.concept_mappings: Dict[str, List[str]] = {
            "citrus": [
                "lemon", "orange", "bergamot", "grapefruit", "lime", "citrus",
                "yuzu", "mandarin", "tangerine", "clementine", "citric acid", "neroli"
            ],
            "smokey": [
                "tobacco", "oud", "leather", "birch tar", "incense", "frankincense",
                "myrrh", "benzoin", "labdanum", "cade", "guaiac wood", "vetiver",
                "patchouli", "smoke", "burnt", "charcoal", "amber", "resin"
            ],
            "smoky": ["tobacco", "oud", "leather", "birch tar", "incense", "frankincense"],
            "woody": ["cedar", "sandalwood", "oak", "pine", "cypress", "vetiver", "wood"],
            "floral": ["rose", "jasmine", "lily", "iris", "violet", "magnolia", "peony"],
            "moisturizing": [
                "hyaluronic acid", "glycerin", "ceramide", "shea butter",
                "squalane", "niacinamide", "peptide", "collagen", "aloe"
            ],
            "vitamin c": [
                "vitamin c", "ascorbic acid", "ascorbate", "ascorbyl",
                "l-ascorbic", "magnesium ascorbyl phosphate"
            ],
            "vitamin b": [
                "vitamin b", "niacinamide", "vitamin b3", "vitamin b5", "panthenol",
                "biotin", "vitamin b12", "thiamine", "riboflavin", "pyridoxine"
            ],
            "vitamin e": [
                "vitamin e", "tocopherol", "tocopheryl", "tocopheryl acetate",
                "alpha-tocopherol", "mixed tocopherols"
            ],
            "vitamin a": ["vitamin a", "retinol", "retinyl", "retinoid", "retinyl palmitate"],
            "anti-aging": [
                "retinol", "retinoid", "bakuchiol", "peptide", "vitamin a",
                "tretinoin", "adapalene", "collagen", "elastin"
            ],
        }

        # Special compound terms that should be preserved as phrases
        self.compound_terms: List[str] = [
            "vitamin a", "vitamin b", "vitamin c", "vitamin d", "vitamin e", "vitamin k",
            "vitamin b1", "vitamin b2", "vitamin b3", "vitamin b5", "vitamin b6", "vitamin b12",
            "hyaluronic acid", "salicylic acid", "glycolic acid", "lactic acid",
            "alpha hydroxy", "beta hydroxy", "shea butter", "cocoa butter",
        ]

        # Category-specific concept mappings
        # Different product categories may interpret the same term differently
        self.category_specific_mappings: Dict[str, Dict[str, List[str]]] = {
            "vanilla": {
                "Fragrance": ["vanilla extract", "vanilla absolute", "vanilla accord", "vanillin"],
                "Makeup": ["nude", "beige", "cream", "vanilla shade", "light brown"],
                "Skincare": ["vanilla extract", "vanilla planifolia", "vanilla oil"],
                "Bath & Body": ["vanilla extract", "vanilla fragrance", "vanilla scent"],
            },
            "rose": {
                "Fragrance": ["rose oil", "rose absolute", "rose damascena", "rose centifolia"],
                "Makeup": ["rose gold", "pink", "rosy", "blush", "rose shade"],
                "Skincare": ["rose water", "rose hip oil", "rose extract", "damask rose"],
            },
            "chocolate": {
                "Fragrance": ["cocoa extract", "chocolate accord", "cacao", "theobroma cacao"],
                "Makeup": ["chocolate brown", "cocoa", "bronze", "brown shade"],
                "Skincare": ["cocoa butter", "cacao extract", "theobroma cacao seed butter"],
                "Bath & Body": ["cocoa butter", "chocolate fragrance", "cacao"],
            },
        }

    def search(
        self,
        query: str,
        brand_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        enable_semantic: bool = True,
        return_all: bool = True,
    ) -> List[SearchResult]:
        """Main search interface for finding products.

        This is the primary entry point for all searches. It orchestrates
        different search strategies based on the query and settings.

        Args:
            query: Search query (e.g., "vitamin c", "smokey fragrance")
            brand_filter: Optional brand name to filter results
            category_filter: Optional category to filter results
            enable_semantic: If True, uses AI-enhanced search with concept expansion.
                           If False, performs exact ingredient matching only.
            return_all: If True, returns all relevant results. If False, limits to top 30.

        Returns:
            List of SearchResult objects sorted by relevance.
        """
        # Check if we have cached results for this exact query
        cache_key = f"{query}_{brand_filter}_{category_filter}_{enable_semantic}"
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]

        # Choose search strategy based on mode
        if not enable_semantic:
            # Exact match mode: only look for the exact query string
            results = self._ingredient_only_search(query, brand_filter, category_filter)
        else:
            # Smart search mode: use semantic search with potential enhancements
            # Step 1: Get initial semantic search results
            initial_results = self._semantic_recall(query, brand_filter, category_filter)

            # Step 2: Determine if we need to enhance results
            # (e.g., if initial results are poor quality)
            need_enhancement = self._need_enhancement(query, initial_results)

            if not need_enhancement:
                # Good initial results, just deduplicate and filter
                unique_results = self._deduplicate(initial_results)
                if return_all:
                    # Apply intelligent filtering with LLM verification
                    results = self._intelligent_filter(
                        query, unique_results, category_filter
                    )
                else:
                    # Return top results without additional filtering
                    results = unique_results[:30]
            else:
                # Poor initial results, apply enhancement strategies
                results = self._enhanced_mixed_search(
                    query, initial_results, brand_filter, category_filter
                )

        # Calculate unified final scores for ranking
        results = self._calculate_final_scores(results)

        # Cache results for faster repeated queries
        self.query_cache[cache_key] = results

        return results

    def _calculate_final_scores(
        self, results: List[SearchResult]
    ) -> List[SearchResult]:
        """Calculate unified final scores for ranking.

        Combines similarity score, relevance score, and match quality into
        a single score for final ranking. Different match types get different
        weight distributions.

        Args:
            results: List of search results to score

        Returns:
            Same list sorted by final score (descending)
        """
        for result in results:
            # Define base weights for score components
            # These will be adjusted based on match type
            similarity_weight: float = 0.3  # Vector similarity contribution
            relevance_weight: float = 0.4  # LLM relevance contribution
            quality_weight: float = 0.3  # Match quality contribution

            # Convert match quality to numerical score
            quality_score: float = 0.3  # Default for "related" matches
            if hasattr(result, "match_quality"):
                if result.match_quality == "exact":
                    quality_score = 1.0  # Exact phrase match gets highest score
                elif result.match_quality == "partial":
                    quality_score = 0.7  # All words present but not as phrase
                else:
                    quality_score = 0.3  # Some relation but not all words

            # Adjust weight distribution based on how the match was found
            if hasattr(result, "match_type"):
                if result.match_type == "exact_ingredient":
                    # Exact ingredient matches rely heavily on relevance
                    relevance_weight = 0.6
                    similarity_weight = 0.1
                    quality_weight = 0.3
                elif result.match_type == "keyword":
                    # Keyword matches balance relevance and quality
                    relevance_weight = 0.5
                    quality_weight = 0.35
                    similarity_weight = 0.15

            # Calculate weighted final score
            final_score = (
                result.similarity_score * similarity_weight
                + result.relevance_score * relevance_weight
                + quality_score * quality_weight
            )

            # Apply bonus for exact phrase matches
            if result.match_quality == "exact":
                # Boost exact matches but cap at 1.0
                final_score = min(final_score + 0.3, 1.0)

            result.final_score = final_score

        # Sort by final score (highest first)
        results.sort(key=lambda x: x.final_score, reverse=True)

        return results

    def _ingredient_only_search(
        self,
        query: str,
        brand_filter: Optional[str],
        category_filter: Optional[str],
    ) -> List[SearchResult]:
        """Perform exact ingredient search without expansions.

        This mode searches for the exact query string in product ingredients
        without any concept expansion or synonym matching.

        Args:
            query: Exact search term to match
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            List of products containing the exact search term
        """
        # In exact match mode, only search for the exact query
        keywords = [query.lower()]

        results = self._keyword_match_search(keywords, brand_filter, category_filter)

        # Mark all results as exact ingredient matches
        for r in results:
            r.match_type = "exact_ingredient"

        return results

    def _extract_smart_keywords(
        self, query: str, use_expansions: bool = True
    ) -> List[str]:
        """Extract keywords with intelligent expansion strategy.

        This method implements a dual strategy:
        1. Always preserve the full query phrase (highest priority)
        2. Also extract individual words for flexibility
        3. Optionally expand concepts using predefined mappings

        Args:
            query: The search query to process
            use_expansions: If False, only return the query itself (for strict mode)

        Returns:
            List of keywords ordered by priority (full phrase first)
        """
        query_lower = query.lower()
        keywords = []

        # ALWAYS add the full query first (highest priority)
        keywords.append(query_lower)

        # If strict mode (no expansions), return immediately
        if not use_expansions:
            return keywords

        # For multi-word queries, keep the whole phrase AND add individual words
        words = query_lower.split()

        # Only split if there are multiple words
        if len(words) > 1:
            # Add individual words (for flexibility)
            for word in words:
                # Skip single letters unless they're part of vitamin names
                if len(word) > 1 or (len(word) == 1 and "vitamin" in query_lower):
                    keywords.append(word)

        # Check if query matches any predefined concepts for expansion
        if query_lower in self.concept_mappings:
            # Add top 3 expansions for the concept
            keywords.extend(self.concept_mappings[query_lower][:3])

        # Then check individual words for concept mappings
        for word in words:
            if word in self.concept_mappings:
                keywords.extend(self.concept_mappings[word][:3])

            # Check category-specific mappings
            if word in self.category_specific_mappings:
                # Add a few expansions from each category
                for category_expansions in self.category_specific_mappings[
                    word
                ].values():
                    keywords.extend(category_expansions[:1])

        # Check compound terms for additional expansions
        for compound in self.compound_terms:
            if compound in query_lower:
                # Add the compound itself if not already there
                if compound not in keywords:
                    keywords.append(compound)
                # Add related expansions
                if compound in self.concept_mappings:
                    keywords.extend(self.concept_mappings[compound][:2])

        # Remove duplicates while preserving order (full query stays first)
        return list(dict.fromkeys(keywords))

    def _need_enhancement(
        self, query: str, initial_results: List[SearchResult]
    ) -> bool:
        """Determine if search results need enhancement.

        Analyzes initial search results to decide if additional search
        strategies (keyword matching, concept expansion) should be applied.

        Args:
            query: The original search query
            initial_results: Results from initial semantic search

        Returns:
            True if enhancement is needed, False otherwise
        """
        if not initial_results:
            return True

        # Check quality metrics
        high_quality = [r for r in initial_results if r.similarity_score > 0.6]
        top_results = initial_results[:20]
        avg_score = (
            sum(r.similarity_score for r in top_results) / len(top_results)
            if top_results
            else 0
        )

        # Don't enhance if we have enough good results
        if len(high_quality) >= 50 and avg_score > 0.55:
            return False

        return True

    def _enhanced_mixed_search(
        self,
        query: str,
        initial_results: List[SearchResult],
        brand_filter: Optional[str],
        category_filter: Optional[str],
    ) -> List[SearchResult]:
        """Apply enhanced search strategies for better results.

        When initial results are poor, this method applies additional
        search techniques including concept expansion and keyword matching.

        Args:
            query: Original search query
            initial_results: Results from initial search
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            Enhanced list of search results
        """
        if len(initial_results) < 20:
            return self._heavy_enhancement(
                query, initial_results, brand_filter, category_filter
            )
        else:
            return self._light_enhancement(
                query, initial_results, brand_filter, category_filter
            )

    def _heavy_enhancement(
        self,
        query: str,
        initial_results: List[SearchResult],
        brand_filter: Optional[str],
        category_filter: Optional[str],
    ) -> List[SearchResult]:
        """Apply heavy enhancement with LLM-powered concept expansion.

        Used when initial results are very poor (< 20 results).
        Uses LLM to understand search intent and expand concepts.

        Args:
            query: Original search query
            initial_results: Poor quality initial results
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            Significantly enhanced search results
        """
        # Analyze what concepts might be missing
        concept_hints = self._analyze_concept_gap(query, initial_results)

        # Expand search concepts using LLM
        expanded_terms = self._smart_expand_concept(
            query, concept_hints, category_filter
        )

        all_results = {}

        # Add initial results
        for r in initial_results:
            r.match_type = "semantic"
            all_results[f"{r.product_id}"] = r

        # Search with expanded terms
        for term in expanded_terms[:5]:
            try:
                term_results = self._semantic_recall_with_threshold(
                    term, brand_filter, category_filter, threshold=0.35
                )
                for r in term_results[:20]:
                    if f"{r.product_id}" not in all_results:
                        r.match_type = "expanded_semantic"
                        all_results[f"{r.product_id}"] = r
            except Exception:
                # Skip terms that fail to process
                continue

        # Add keyword matches
        keyword_results = self._keyword_match_search(
            expanded_terms, brand_filter, category_filter
        )
        for r in keyword_results[:50]:
            if f"{r.product_id}" not in all_results:
                r.match_type = "keyword"
                all_results[f"{r.product_id}"] = r

        # Merge and rerank results
        merged_results = list(all_results.values())
        final_results = self._intelligent_rerank(query, expanded_terms, merged_results)

        return final_results

    def _light_enhancement(
        self,
        query: str,
        initial_results: List[SearchResult],
        brand_filter: Optional[str],
        category_filter: Optional[str],
    ) -> List[SearchResult]:
        """Apply light enhancement with keyword supplementation.

        Used when initial results are moderate quality.
        Adds keyword-based matches to supplement semantic results.

        Args:
            query: Original search query
            initial_results: Moderate quality initial results
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            Lightly enhanced search results
        """
        # Keep good results from initial search
        good_results = [r for r in initial_results if r.similarity_score > 0.5]
        for r in good_results:
            r.match_type = "semantic"

        # Extract keywords with expansions
        simple_terms = self._extract_smart_keywords(
            query, use_expansions=True
        ) + self._get_simple_expansions(query, category_filter)

        # Perform keyword search
        keyword_results = self._keyword_match_search(
            simple_terms, brand_filter, category_filter
        )

        # Merge results, avoiding duplicates
        all_results = {f"{r.product_id}": r for r in good_results}
        for r in keyword_results[:30]:
            if f"{r.product_id}" not in all_results:
                r.match_type = "keyword"
                all_results[f"{r.product_id}"] = r

        final_results = list(all_results.values())

        # Calculate relevance for keyword matches
        for result in final_results:
            if result.ingredients and result.relevance_score == 0:
                ingredients_lower = result.ingredients.lower()
                match_count = sum(1 for term in simple_terms if term in ingredients_lower)
                if match_count > 0:
                    result.relevance_score = min(0.3 + match_count * 0.1, 0.9)
                    matched = []
                    for term in simple_terms:
                        if term in ingredients_lower:
                            for ing in result.ingredients.split(",")[:20]:
                                if term in ing.lower():
                                    matched.append(ing.strip())
                                    break
                    result.matched_ingredients = matched[:5]

        # Sort by relevance
        final_results.sort(
            key=lambda x: (
                x.relevance_score if x.relevance_score > 0 else x.similarity_score
            ),
            reverse=True,
        )

        return final_results

    def _analyze_concept_gap(
        self, query: str, results: List[SearchResult]
    ) -> List[str]:
        """Analyze initial results to find common ingredients.

        Identifies frequently occurring ingredients in top results
        to understand what the search might be missing.

        Args:
            query: Original search query
            results: Initial search results

        Returns:
            List of common ingredients found in results
        """
        if len(results) < 3 or all(r.similarity_score < 0.4 for r in results[:10]):
            return []

        # Count ingredient frequency
        ingredient_freq = defaultdict(int)
        for r in results[:20]:
            if r.ingredients:
                for ing in r.ingredients.split(",")[:10]:
                    ing_clean = ing.strip().lower()
                    if len(ing_clean) > 2:
                        ingredient_freq[ing_clean] += 1

        # Return top frequent ingredients
        sorted_ingredients = sorted(ingredient_freq.items(), key=lambda x: x[1], reverse=True)
        return [ing for ing, _ in sorted_ingredients[:5]]

    def _smart_expand_concept(
        self,
        query: str,
        hints: List[str],
        category_filter: Optional[str] = None,
    ) -> List[str]:
        """Expand search concepts using multiple strategies.

        Combines predefined mappings, category-specific expansions,
        and LLM-based understanding to expand abstract concepts.

        Args:
            query: Original search query
            hints: Common ingredients from initial results
            category_filter: Optional category context

        Returns:
            List of expanded search terms
        """
        cache_key = f"{query}_{','.join(hints)}_{category_filter}"
        if cache_key in self.concept_expansion_cache:
            return self.concept_expansion_cache[cache_key]

        expanded = []
        query_lower = query.lower()

        # Check category-specific mappings first
        for term in query_lower.split():
            if term in self.category_specific_mappings:
                if category_filter and category_filter in self.category_specific_mappings[term]:
                    category_terms = self.category_specific_mappings[term][category_filter]
                    expanded.extend(category_terms)
                else:
                    for cat_terms in self.category_specific_mappings[term].values():
                        expanded.extend(cat_terms[:2])

        # Check general concept mappings
        for concept, terms in self.concept_mappings.items():
            if concept in query_lower:
                expanded.extend(terms)

        # If we have enough expansions, return them
        if len(expanded) >= 10:
            expanded = list(dict.fromkeys(expanded))[:20]
            self.concept_expansion_cache[cache_key] = expanded
            return expanded

        # Use LLM for additional expansions if needed
        if len(expanded) < 5:
            category_context = ""
            if category_filter:
                category_map = {
                    "fragrance": "Since this is for FRAGRANCE products, focus on scent-related ingredients.",
                    "makeup": "Since this is for MAKEUP products, consider both color pigments and texture ingredients.",
                    "skincare": "Since this is for SKINCARE products, focus on active ingredients and their effects.",
                    "bath & body": "Since this is for BATH & BODY products, consider both scent and skin-feel ingredients.",
                }
                category_context = category_map.get(category_filter.lower(), "")

            prompt = f"""
            User is searching for cosmetic products with: "{query}"
            {category_context}

            {'Current matching products contain: ' + ', '.join(hints[:5]) if hints else ''}

            List 15 specific cosmetic ingredients that would create or contribute to "{query}".
            Return ONLY comma-separated ingredient names.
            """

            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=150,
                )

                llm_terms = response.choices[0].message.content.strip().split(",")
                llm_terms_clean = [term.strip().lower() for term in llm_terms]
                expanded.extend(llm_terms_clean)

            except Exception:
                # If LLM call fails, continue with existing expansions
                pass

        expanded = list(dict.fromkeys(expanded))[:20]
        self.concept_expansion_cache[cache_key] = expanded

        return expanded

    def _get_simple_expansions(
        self, query: str, category_filter: Optional[str] = None
    ) -> List[str]:
        """Get simple query expansions without LLM.

        Uses only predefined mappings for fast expansion without API calls.

        Args:
            query: Search query to expand
            category_filter: Optional category context

        Returns:
            List of expansion terms from predefined mappings
        """
        query_lower = query.lower()
        expansions = []

        # Check for compound terms first
        for compound in self.compound_terms:
            if compound in query_lower:
                # Normalize spacing in compound terms
                concept_key = compound.replace(" ", " ")
                if concept_key in self.concept_mappings:
                    expansions.extend(self.concept_mappings[concept_key][:5])
                    return expansions  # Return early for compound terms

        # Then check individual words
        for term in query_lower.split():
            if term in self.category_specific_mappings:
                if (
                    category_filter
                    and category_filter in self.category_specific_mappings[term]
                ):
                    expansions.extend(
                        self.category_specific_mappings[term][category_filter][:3]
                    )

        # Check concept mappings
        for concept, terms in self.concept_mappings.items():
            if concept in query_lower:
                expansions.extend(terms[:5])
                break

        return expansions

    def _keyword_match_search(
        self,
        keywords: List[str],
        brand_filter: Optional[str],
        category_filter: Optional[str],
    ) -> List[SearchResult]:
        """Search products using keyword matching.

        Performs text-based search on product ingredients and names,
        with smart ranking that prioritizes exact phrase matches.

        Args:
            keywords: List of keywords to search (first is full phrase if multi-word)
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            Products matching the keywords, ranked by match quality
        """
        expr = self._build_filter_expr(brand_filter, category_filter)

        # Create dummy embedding for retrieval (we only need metadata)
        dummy_embedding = [0.0] * 1536
        search_params = {"metric_type": "IP", "params": {"nprobe": 10}}

        results = self.collection.search(
            data=[dummy_embedding],
            anns_field="embedding",
            param=search_params,
            limit=3000,
            expr=expr,
            output_fields=[
                "product_id",
                "product_name",
                "brand_name",
                "category",
                "ingredients",
            ],
        )

        matched_products = []

        # Process each product and check for keyword matches
        for hit in results[0]:
            ingredients = hit.get("ingredients", "").lower()
            product_name = hit.get("product_name", "").lower()

            # Skip products without ingredients
            if not ingredients:
                continue

            # Calculate match scores with priority for exact phrases
            match_score = 0
            matched_terms = []

            # Check each keyword (full phrase is first in the list)
            for i, kw in enumerate(keywords):
                if kw in ingredients or kw in product_name:
                    matched_terms.append(kw)
                    # Give higher weight to exact phrase match
                    if i == 0 and " " in kw:  # It's the full phrase
                        match_score += 1.0  # High score for exact phrase
                    else:
                        match_score += 0.3  # Lower score for individual words

            # Only add products with at least one keyword match
            if matched_terms:
                # Calculate relevance score based on match type
                if (
                    len(matched_terms) == 1
                    and matched_terms[0] == keywords[0]
                    and " " in keywords[0]
                ):
                    # Only exact phrase matched
                    relevance = 0.9
                elif keywords[0] in matched_terms and " " in keywords[0]:
                    # Exact phrase plus other words
                    relevance = 1.0
                elif len(matched_terms) == len(keywords) - 1:
                    # All individual words matched but not as phrase
                    relevance = 0.7
                else:
                    # Partial match
                    relevance = min(0.3 + (len(matched_terms) * 0.15), 0.6)

                # Create search result with calculated scores
                product = SearchResult(
                    product_id=hit.get("product_id"),
                    product_name=hit.get("product_name"),
                    brand_name=hit.get("brand_name"),
                    category=hit.get("category"),
                    ingredients=hit.get("ingredients", ""),
                    similarity_score=min(match_score, 1.0),
                    relevance_score=relevance,
                )

                # Determine match quality based on what matched
                if keywords[0] in matched_terms and " " in keywords[0]:
                    # Exact phrase matched
                    product.match_quality = "exact"
                elif len(keywords) > 1 and all(
                    kw in matched_terms for kw in keywords[1:]
                ):
                    # All individual words matched
                    product.match_quality = "partial"
                else:
                    # Some words matched
                    product.match_quality = "related"

                # Store matched ingredients/terms
                product.matched_ingredients = matched_terms[:5]

                matched_products.append(product)

        # Sort by relevance score (prioritizes exact phrase matches)
        matched_products.sort(
            key=lambda x: (x.relevance_score, x.similarity_score), reverse=True
        )

        return matched_products

    def _semantic_recall_with_threshold(
        self,
        query: str,
        brand_filter: Optional[str],
        category_filter: Optional[str],
        threshold: float,
    ) -> List[SearchResult]:
        """Perform semantic search with custom similarity threshold.

        Uses OpenAI embeddings to find semantically similar products.

        Args:
            query: Search query to embed
            brand_filter: Optional brand filter
            category_filter: Optional category filter
            threshold: Minimum similarity score to include results

        Returns:
            Products above the similarity threshold
        """
        # Generate embedding for the search query
        response = self.openai_client.embeddings.create(
            input=f"cosmetic products with {query}", model="text-embedding-3-small"
        )
        query_embedding = response.data[0].embedding

        expr = self._build_filter_expr(brand_filter, category_filter)

        # Configure search parameters for vector similarity search
        search_params = {"metric_type": "IP", "params": {"nprobe": 30}}

        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=self.config["max_recall_size"],
            expr=expr,
            output_fields=[
                "product_id",
                "product_name",
                "brand_name",
                "category",
                "ingredients",
            ],
        )

        candidates = []
        for hit in results[0]:
            if hit.distance >= threshold:
                candidate = SearchResult(
                    product_id=hit.get("product_id"),
                    product_name=hit.get("product_name"),
                    brand_name=hit.get("brand_name"),
                    category=hit.get("category"),
                    ingredients=hit.get("ingredients", ""),
                    similarity_score=hit.distance,
                )
                candidates.append(candidate)

        return candidates

    def _intelligent_rerank(
        self,
        original_query: str,
        expanded_terms: List[str],
        candidates: List[SearchResult],
    ) -> List[SearchResult]:
        """Rerank results with intelligent scoring.

        Applies sophisticated reranking that prioritizes:
        1. Exact phrase matches
        2. All words present
        3. Expanded term matches

        Args:
            original_query: The original search query
            expanded_terms: Expanded search terms
            candidates: Products to rerank

        Returns:
            Reranked list of products
        """
        query_lower = original_query.lower()

        for candidate in candidates:
            base_score = candidate.similarity_score

            # Apply type-based weights
            type_weight = {
                "semantic": 1.0,
                "expanded_semantic": 0.8,
                "keyword": 0.6,
                "exact_ingredient": 0.9,
            }
            base_score *= type_weight.get(candidate.match_type, 0.5)

            if candidate.ingredients:
                ingredients_lower = candidate.ingredients.lower()
                product_name_lower = (
                    candidate.product_name.lower() if candidate.product_name else ""
                )

                # Priority 1: Check for exact phrase match
                if query_lower in ingredients_lower or query_lower in product_name_lower:
                    base_score += 0.5  # Big boost for exact phrase

                # Priority 2: Check if all individual words are present
                query_words = query_lower.split()
                if len(query_words) > 1:
                    all_words_present = all(
                        word in ingredients_lower or word in product_name_lower
                        for word in query_words
                    )
                    if all_words_present:
                        base_score += 0.3  # Medium boost for all words present
                else:
                    # Single word query
                    if query_lower in ingredients_lower:
                        base_score += 0.2

                # Priority 3: Count expanded term matches
                match_count = sum(
                    1 for term in expanded_terms if term in ingredients_lower
                )
                base_score += min(match_count * 0.03, 0.2)  # Smaller boost

                # Set match quality
                if query_lower in ingredients_lower or query_lower in product_name_lower:
                    candidate.match_quality = "exact"
                elif len(query_words) > 1 and all(
                    word in ingredients_lower or word in product_name_lower
                    for word in query_words
                ):
                    candidate.match_quality = "partial"
                else:
                    candidate.match_quality = "related"

                # Extract matched ingredients
                matched = []
                if query_lower in ingredients_lower:
                    matched.append(f"'{query_lower}' (exact)")

                for term in expanded_terms:
                    if term in ingredients_lower and term != query_lower:
                        for ing in candidate.ingredients.split(","):
                            if term in ing.lower():
                                matched.append(ing.strip())
                                break
                candidate.matched_ingredients = matched[:5]

            candidate.relevance_score = min(base_score, 1.0)

        # Filter out low relevance results and sort
        filtered = [c for c in candidates if c.relevance_score >= 0.25]
        filtered.sort(key=lambda x: x.relevance_score, reverse=True)

        return filtered

    def _semantic_recall(
        self,
        query: str,
        brand_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Perform standard semantic recall with default threshold.

        Args:
            query: Search query
            brand_filter: Optional brand filter
            category_filter: Optional category filter

        Returns:
            Semantic search results
        """
        return self._semantic_recall_with_threshold(
            query,
            brand_filter,
            category_filter,
            threshold=self.config["semantic_threshold"],
        )

    def _deduplicate(self, candidates: List[SearchResult]) -> List[SearchResult]:
        """Remove duplicate products from results.

        Deduplicates based on product name and brand combination,
        keeping the result with the highest score.

        Args:
            candidates: List of potentially duplicate results

        Returns:
            Deduplicated list of results
        """
        seen = {}
        for candidate in candidates:
            key = f"{candidate.product_name}_{candidate.brand_name}"
            if key not in seen or candidate.similarity_score > seen[key].similarity_score:
                seen[key] = candidate
        return list(seen.values())

    def _intelligent_filter(
        self,
        query: str,
        candidates: List[SearchResult],
        category_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Apply intelligent filtering with LLM verification.

        Uses LLM to verify relevance of search results, especially
        for results with moderate similarity scores.

        Args:
            query: Original search query
            candidates: Products to filter
            category_filter: Optional category context

        Returns:
            Filtered and verified results
        """
        high_confidence = []
        need_verification = []

        # Separate high confidence results from those needing verification
        for candidate in candidates:
            if candidate.similarity_score > self.config["direct_match_threshold"]:
                # Very high similarity, no verification needed
                high_confidence.append(candidate)
                candidate.relevance_score = 1.0
            elif candidate.similarity_score > self.config["semantic_threshold"]:
                # Moderate similarity, needs LLM verification
                need_verification.append(candidate)

        # Verify moderate confidence results
        if need_verification:
            verified = self._batch_verify_relevance(
                query, need_verification, category_filter
            )
            high_confidence.extend(verified)

        # Extract matched ingredients for display
        for result in high_confidence:
            result.matched_ingredients = self._extract_matched_ingredients(
                query, result.ingredients
            )

        # Sort by relevance and similarity scores
        high_confidence.sort(
            key=lambda x: (x.relevance_score, x.similarity_score), reverse=True
        )

        return high_confidence

    def _batch_verify_relevance(
        self,
        query: str,
        candidates: List[SearchResult],
        category_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Verify relevance of multiple products using LLM.

        Processes products in batches for efficiency.

        Args:
            query: Search query for context
            candidates: Products to verify
            category_filter: Optional category context

        Returns:
            List of verified relevant products
        """
        verified_results = []
        batch_size = self.config["batch_size"]

        for i in range(0, len(candidates), batch_size):
            batch = candidates[i : i + batch_size]
            try:
                # Try LLM verification
                batch_results = self._verify_batch(query, batch, category_filter)
                verified_results.extend(batch_results)
            except Exception:
                # Fall back to keyword-based verification if LLM fails
                fallback_results = self._fallback_verify(query, batch)
                verified_results.extend(fallback_results)

        return verified_results

    def _verify_batch(
        self,
        query: str,
        batch: List[SearchResult],
        category_filter: Optional[str] = None,
    ) -> List[SearchResult]:
        """Verify relevance of a batch using LLM.

        Args:
            query: Search query for context
            batch: Batch of products to verify
            category_filter: Optional category context

        Returns:
            Verified relevant products from the batch
        """
        products_info = []

        # Prepare product information for LLM
        for i, product in enumerate(batch):
            # Limit ingredients to prevent token overflow
            ingredients = (
                product.ingredients[:300]
                if product.ingredients
                else "No ingredients listed"
            )
            products_info.append(
                f"Product{i+1}: {product.product_name}\n"
                f"Category: {product.category}\n"
                f"Ingredients: {ingredients}"
            )

        category_hint = ""
        if category_filter:
            category_hint = f"\nNote: User is specifically looking in {category_filter} category."

        prompt = f"""
        User is searching for: "{query}"{category_hint}

        Evaluate if these products match the search intent.

        {chr(10).join(products_info)}

        For each product, respond with EXACTLY this format:
        Product1:yes:0.8
        Product2:no:0.2
        Product3:yes:0.9
        """

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )

            result_text = response.choices[0].message.content.strip()
            verified = []

            for line in result_text.split("\n"):
                try:
                    if ":" in line:
                        parts = line.split(":")
                        if len(parts) >= 3:
                            product_num = int(re.search(r"\d+", parts[0]).group()) - 1
                            is_relevant = "yes" in parts[1].lower()
                            score = float(parts[2])

                            if product_num < len(batch) and is_relevant:
                                batch[product_num].relevance_score = score
                                verified.append(batch[product_num])
                except Exception:
                    # Skip malformed responses
                    continue

            return verified

        except Exception:
            # If LLM fails, use fallback verification
            return self._fallback_verify(query, batch)

    def _fallback_verify(
        self, query: str, batch: List[SearchResult]
    ) -> List[SearchResult]:
        """Fallback verification using keyword matching.

        Used when LLM verification fails or is unavailable.

        Args:
            query: Search query
            batch: Products to verify

        Returns:
            Products verified through keyword matching
        """
        verified = []
        query_lower = query.lower()

        # Get search terms from mappings
        search_terms = []
        for key, expansions in self.concept_mappings.items():
            if key in query_lower:
                search_terms.extend(expansions)

        if not search_terms:
            search_terms = query_lower.split()

        # Check each product
        for product in batch:
            if not product.ingredients:
                continue

            ingredients_lower = product.ingredients.lower()

            # Count matching terms
            match_count = sum(1 for term in search_terms if term in ingredients_lower)
            if match_count > 0:
                product.relevance_score = min(0.5 + (match_count * 0.1), 1.0)
                verified.append(product)

        return verified

    def _extract_matched_ingredients(
        self, query: str, ingredients: str
    ) -> List[str]:
        """Extract ingredients that match the search query.

        Args:
            query: Search query
            ingredients: Comma-separated ingredient list

        Returns:
            List of ingredients that match the query or its expansions
        """
        if not ingredients:
            return []

        ingredient_list = [ing.strip() for ing in ingredients.split(",")]
        query_lower = query.lower()

        matched = []

        # Get expanded terms
        expanded_terms = []
        for key, terms in self.concept_mappings.items():
            if key in query_lower:
                expanded_terms.extend(terms)

        if not expanded_terms:
            expanded_terms = query_lower.split()

        # Find matching ingredients
        for ing in ingredient_list[:30]:
            ing_lower = ing.lower()
            if any(term in ing_lower for term in expanded_terms):
                matched.append(ing)

        return matched[:5]

    def _build_filter_expr(
        self, brand: Optional[str], category: Optional[str]
    ) -> Optional[str]:
        """Build Milvus filter expression for brand/category.

        Args:
            brand: Brand name to filter by
            category: Category to filter by

        Returns:
            Milvus filter expression string or None
        """
        conditions = []

        if brand and brand != "All":
            conditions.append(f'brand_name == "{brand}"')

        if category and category != "All":
            conditions.append(f'category == "{category}"')

        return " and ".join(conditions) if conditions else None


# =================== Streamlit UI Configuration and Setup ===================

# Page configuration
st.set_page_config(
    page_title="Sephora Intelligent Ingredient Search",
    page_icon="💄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main {
        padding: 1rem 2rem;
        max-width: 1400px;
        margin: 0 auto;
    }
    .stButton>button {
        background-color: #E8F4FD;
        color: #000000;
        font-weight: 600;
        border-radius: 8px;
        border: 1px solid #D0E7F9;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #D0E7F9;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .result-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #000000;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        transition: transform 0.2s ease;
    }
    .result-card:hover {
        transform: translateX(5px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .metric-badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        margin: 0.25rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .score-high {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .score-medium {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    .score-low {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        color: #333;
    }
    .ingredient-tag {
        display: inline-block;
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        padding: 0.35rem 0.75rem;
        margin: 0.25rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        color: #495057;
    }
    .filter-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
    h1 {
        color: #000000;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #6c757d;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .stSelectbox > div > div {
        background: white;
        border-radius: 8px;
    }
    .stTextInput > div > div {
        background: white;
        border-radius: 8px;
    }
    .stRadio > div {
        background: white;
        padding: 0.5rem;
        border-radius: 8px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Initialize the search system in session state for persistence across reruns
if "search_system" not in st.session_state:
    with st.spinner("🔄 Initializing search system..."):
        try:
            st.session_state.search_system = IntelligentIngredientSearch()
            st.session_state.initialized = True
        except ValueError as e:
            st.error(f"❌ Configuration Error: {str(e)}")
            st.info(
                "Please add your OpenAI API key to the .env file:\n"
                "1. Create a .env file in the project root\n"
                "2. Add: OPENAI_API_KEY=your-key-here"
            )
            st.session_state.initialized = False
        except Exception as e:
            st.error(f"❌ Failed to initialize search system: {str(e)}")
            st.info(
                "Please make sure the database is properly initialized by running "
                "the setup cells in search.ipynb"
            )
            st.session_state.initialized = False
else:
    st.session_state.initialized = True

# Initialize search state variables
# These persist across Streamlit reruns to maintain user context
if "search_results" not in st.session_state:
    st.session_state.search_results = None
if "search_query" not in st.session_state:
    st.session_state.search_query = None
if "search_settings" not in st.session_state:
    st.session_state.search_settings = None

# Application header
st.title("💄 Sephora Intelligent Ingredient Search")
st.markdown(
    "<p class='subtitle'>Discover products by ingredients, concepts, and characteristics</p>",
    unsafe_allow_html=True,
)

# Main search input field
search_query = st.text_input(
    "🔍 What are you looking for?",
    placeholder="Try: vitamin c, retinol, vanilla fragrance, smokey scent, moisturizing...",
    key="search_input",
    label_visibility="visible",
)

# Search filters and options in collapsible section
with st.expander("⚙️ Search Filters & Options", expanded=False):
    col1, col2, col3 = st.columns(3)

    with col1:
        # Category filter
        categories = ["All", "Skincare", "Makeup", "Fragrance", "Bath & Body", "Hair"]
        selected_category = st.selectbox(
            "📦 Category", categories, help="Filter products by category"
        )
        category_filter = None if selected_category == "All" else selected_category

    with col2:
        # Brand filter
        brand_input = st.text_input(
            "🏷️ Brand Name",
            placeholder="e.g., CHANEL, Dior",
            help="Enter a specific brand name (optional)",
        )
        brand_filter = brand_input.strip() if brand_input else None

    with col3:
        # Number of results
        num_results = st.select_slider(
            "📊 Number of Results",
            options=[5, 10, 15, 20, 30, 50, 100, 200, "All"],
            value=10,
            help="How many results to display",
        )

# Search mode selection - Smart vs Exact
search_mode = st.radio(
    "🎯 Search Mode",
    options=["Smart Search (AI-Enhanced)", "Exact Ingredient Match"],
    index=0,
    help=(
        "**Smart Search**: Expands concepts (e.g., vitamin b → niacinamide, panthenol). "
        "**Exact Match**: Searches ONLY for the exact phrase you type, no synonyms or expansions."
    ),
    horizontal=True,
)

# Display mode selection - List vs Visual
display_mode = st.radio(
    "📊 Display Mode",
    options=["List View", "Interactive Visual Mode"],
    index=0,
    help=(
        "**List View**: Traditional product list. "
        "**Visual Mode**: Interactive charts showing distribution across categories and brands."
    ),
    horizontal=True,
)

# Convert search mode to boolean flag
enable_semantic = search_mode == "Smart Search (AI-Enhanced)"

# Action buttons with centered layout
col1, col2, col3, col4, col5 = st.columns([3, 0.8, 0.8, 0.4, 3])
with col2:
    search_button = st.button("🔍 Search", type="primary", use_container_width=True)
with col3:
    clear_button = st.button("🔄 Clear", use_container_width=True)

# Handle clear button - reset all search state
if clear_button:
    st.session_state.search_results = None
    st.session_state.search_query = None
    st.session_state.search_settings = None
    st.rerun()

# Execute search when button is clicked
if search_button and search_query:
    if st.session_state.initialized:
        with st.spinner(f'🔎 Searching for "{search_query}"...'):
            try:
                # Perform the search with selected parameters
                results = st.session_state.search_system.search(
                    query=search_query,
                    brand_filter=brand_filter,
                    category_filter=category_filter,
                    enable_semantic=enable_semantic,
                    return_all=True,
                )

                # Store results and settings in session state
                st.session_state.search_results = results
                st.session_state.search_query = search_query
                st.session_state.search_settings = {
                    "category": selected_category,
                    "brand": brand_filter,
                    "mode": search_mode,
                    "display_mode": display_mode,
                    "num_results": num_results,
                }
            except Exception as e:
                st.error(f"❌ Search failed: {str(e)}")
    else:
        st.error("Search system not initialized. Please check the database setup.")


# =================== Visualization Functions ===================


def display_visual_mode(results: List[SearchResult], query: str) -> None:
    """Display interactive visualizations of search results.

    Creates multiple interactive charts including:
    - Overall statistics
    - Category distribution pie chart
    - Top brands bar chart
    - Top products table

    Args:
        results: List of search results to visualize
        query: Original search query for context
    """
    # Convert results to DataFrame for easier manipulation
    df = pd.DataFrame(
        [
            {
                "Product": r.product_name,
                "Brand": r.brand_name,
                "Category": r.category,
                "Score": r.final_score if hasattr(r, "final_score") else r.relevance_score,
                "Match Type": r.match_quality if hasattr(r, "match_quality") else "related",
            }
            for r in results
        ]
    )

    # Display overall statistics in metric cards
    st.markdown("### 📊 Search Results Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Products", len(results))
    with col2:
        st.metric("Categories", df["Category"].nunique())
    with col3:
        st.metric("Brands", df["Brand"].nunique())
    with col4:
        avg_score = df["Score"].mean()
        st.metric("Avg Match Score", f"{avg_score:.1%}")

    st.divider()

    # Create side-by-side visualizations
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📦 Category Distribution")

        # Get category distribution
        category_counts = df["Category"].value_counts()

        # Use muted professional color palette
        colors = [
            "#8B9DC3",
            "#DFE3EE",
            "#3B5998",
            "#F7F7F7",
            "#4267B2",
            "#898F9C",
            "#BEC3C9",
            "#1C1E21",
            "#E4E6EB",
            "#65676B",
        ]

        # Create donut chart for category distribution
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=category_counts.index,
                    values=category_counts.values,
                    hole=0.3,  # Create donut chart
                    marker=dict(colors=colors[: len(category_counts)]),
                    textinfo="label+percent",
                    textposition="inside",  # Keep labels inside to prevent cutoff
                )
            ]
        )

        fig_pie.update_layout(
            height=500,
            showlegend=False,  # Hide legend to save space
            margin=dict(t=50, b=50, l=20, r=20),
            font=dict(size=13),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown("#### 🏷️ Top 15 Brands")

        # Get top 15 brands, sorted for horizontal bar chart
        top_brands = df["Brand"].value_counts().head(15).sort_values(ascending=True)

        # Create horizontal bar chart for top brands
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=top_brands.values,
                    y=top_brands.index,
                    orientation="h",
                    marker=dict(
                        color="#8B9DC3",  # Consistent muted blue
                        line=dict(color="#65676B", width=1),
                    ),
                    text=top_brands.values,
                    textposition="outside",
                )
            ]
        )

        fig_bar.update_layout(
            height=500,
            xaxis_title="Number of Products",
            yaxis_title="",
            showlegend=False,
            margin=dict(l=150, r=50, t=50, b=50),
            font=dict(size=14),
            yaxis=dict(tickfont=dict(size=12)),
            xaxis=dict(
                range=[0, max(top_brands.values) * 1.15]
            ),  # Extra space for labels
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # Display top products in a formatted table
    st.markdown("#### 🏆 Top 20 Products")

    top_n = min(20, len(df))
    # Get top products by score
    top_products = df.nlargest(top_n, "Score")

    # Format for display
    display_df = top_products[
        ["Product", "Brand", "Category", "Score", "Match Type"]
    ].copy()
    display_df["Score"] = display_df["Score"].apply(lambda x: f"{x:.1%}")
    display_df.index = range(1, len(display_df) + 1)

    # Display formatted dataframe with column configurations
    st.dataframe(
        display_df,
        use_container_width=True,
        column_config={
            "Product": st.column_config.TextColumn("Product", width="large"),
            "Brand": st.column_config.TextColumn("Brand", width="medium"),
            "Category": st.column_config.TextColumn("Category", width="medium"),
            "Score": st.column_config.TextColumn("Score", width="small"),
            "Match Type": st.column_config.TextColumn("Match Type", width="small"),
        },
    )


# =================== Results Display Section ===================

# Display search results if available
if st.session_state.search_results is not None:
    # Retrieve stored search state
    results = st.session_state.search_results
    query = st.session_state.search_query
    settings = st.session_state.search_settings
    num_results = settings.get("num_results", 10)

    # Convert "All" to actual number
    if num_results == "All":
        num_results = len(results)

    # Display results summary
    st.divider()

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f'### 📋 Results for "{query}"')
    with col2:
        st.metric("Total Found", f"{len(results)} products")
    with col3:
        showing_num = len(results) if num_results == "All" else min(num_results, len(results))
        st.metric("Showing", f"{showing_num} products")

    # Build information display about applied filters
    info_parts = []

    # Add search mode information
    if settings.get("mode") == "Exact Ingredient Match":
        info_parts.append("🎯 **Mode:** Exact Match (no expansions)")
    else:
        info_parts.append("🧠 **Mode:** Smart Search (with expansions)")

    # Add filter information
    if settings.get("category") and settings["category"] != "All":
        info_parts.append(f"**Category:** {settings['category']}")
    if settings.get("brand"):
        info_parts.append(f"**Brand:** {settings['brand']}")

    st.info(" | ".join(info_parts))

    # Display results based on selected mode
    if results:
        if settings.get("display_mode") == "Interactive Visual Mode":
            # Show interactive visualizations
            display_visual_mode(results, query)
        else:
            # Show traditional list view
            # Limit results to requested number
            if num_results == "All" or num_results > len(results):
                display_results = results
            else:
                display_results = results[:num_results]

            # Display each product result in a card format
            for idx, result in enumerate(display_results, 1):
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 1])

                    with col1:
                        st.markdown(f"### {idx}. {result.product_name}")
                        st.markdown(
                            f"**Brand:** {result.brand_name} | **Category:** {result.category}"
                        )

                    with col2:
                        # Display similarity score with color coding
                        score = result.similarity_score
                        score_class = (
                            "score-high"
                            if score > 0.7
                            else "score-medium"
                            if score > 0.5
                            else "score-low"
                        )
                        st.markdown(
                            f'<span class="metric-badge {score_class}">Similarity: {score:.2f}</span>',
                            unsafe_allow_html=True,
                        )

                    with col3:
                        # Display final match score
                        if hasattr(result, "final_score") and result.final_score > 0:
                            final = result.final_score
                            score_class = (
                                "score-high"
                                if final > 0.7
                                else "score-medium"
                                if final > 0.5
                                else "score-low"
                            )
                            st.markdown(
                                f'<span class="metric-badge {score_class}">Match: {final:.1%}</span>',
                                unsafe_allow_html=True,
                            )
                        elif result.relevance_score > 0:
                            # Use relevance score as fallback
                            rel_score = result.relevance_score
                            score_class = (
                                "score-high"
                                if rel_score > 0.7
                                else "score-medium"
                                if rel_score > 0.5
                                else "score-low"
                            )
                            st.markdown(
                                f'<span class="metric-badge {score_class}">Relevance: {rel_score:.2f}</span>',
                                unsafe_allow_html=True,
                            )

                    # Display match type with icons
                    if hasattr(result, "match_type"):
                        match_type_display = {
                            "semantic": "🧠 Semantic Match",
                            "keyword": "🔤 Keyword Match",
                            "exact_ingredient": "✅ Exact Ingredient",
                            "expanded_semantic": "🔍 Expanded Search",
                        }
                        st.caption(match_type_display.get(result.match_type, result.match_type))

                    # Display matched ingredients as tags
                    if result.matched_ingredients:
                        st.markdown("**Matched Ingredients:**")
                        ingredients_html = " ".join(
                            [
                                f'<span class="ingredient-tag">{ing}</span>'
                                for ing in result.matched_ingredients
                            ]
                        )
                        st.markdown(ingredients_html, unsafe_allow_html=True)

                    # Display full ingredient list in expandable section
                    if result.ingredients:
                        with st.expander("View all ingredients"):
                            ingredients_list = result.ingredients.split(", ")
                            # Arrange in columns for readability
                            n_cols = 3
                            cols = st.columns(n_cols)
                            for i, ing in enumerate(ingredients_list):
                                cols[i % n_cols].write(f"• {ing}")

                    st.divider()

        # Show hint about more results if applicable
        if num_results != "All" and len(results) > num_results:
            st.info(
                f"💡 Showing {num_results} of {len(results)} total results. "
                f"Adjust the results slider to see more."
            )
    else:
        st.warning(
            "🔍 No products found matching your search criteria. "
            "Try adjusting your filters or using different search terms."
        )

# Application footer
st.divider()
col1, col2, col3 = st.columns(3)
with col2:
    st.markdown(
        """
    <div style="text-align: center; color: #6c757d; padding: 1rem;">
        <p>Powered by OpenAI & Milvus</p>
        <p style="font-size: 0.85rem;">© 2024 Sephora Search System</p>
    </div>
    """,
        unsafe_allow_html=True,
    )