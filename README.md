# Sephora Intelligent Ingredient Search System

A powerful search system for Sephora products using AI-enhanced semantic search and ingredient matching.

## Features

- **Smart Search (AI-Enhanced)**: Uses OpenAI embeddings and intelligent concept expansion to find products based on abstract concepts
- **Exact Ingredient Match**: Searches for products containing specific ingredients
- **Category & Brand Filtering**: Filter results by product category and brand
- **Intelligent Context Understanding**: Handles ambiguous terms based on category context (e.g., "vanilla" in Fragrance vs Makeup)
- **Match Type Indicators**: Shows whether results are from semantic, keyword, or expanded searches
- **Matched Ingredients Display**: Highlights which ingredients matched your search

## Setup

### Prerequisites
1. Python 3.8 or higher
2. Milvus database initialized with product data (run the notebook cells first)

### Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure the Milvus database is initialized:
- Run all cells in `search.ipynb` to create and populate the database
- The database path will be saved to `data/current_db_path.txt`

### Running the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

### Search Modes

1. **Smart Search (AI-Enhanced)**
   - Automatically expands concepts (e.g., "citrus" → lemon, orange, bergamot)
   - Uses semantic understanding to find related products
   - Best for abstract concepts or when you want broader results

2. **Exact Ingredient Match**
   - Only finds products containing the exact ingredients you specify
   - Best when you know the specific ingredient name

### Filters

- **Category**: Filter by Skincare, Makeup, Fragrance, Bath & Body, or Hair
- **Brand**: Enter a specific brand name to filter results

### Example Searches

- **Skincare**: "vitamin c", "retinol", "hyaluronic acid", "anti-aging"
- **Fragrance**: "vanilla", "citrus", "woody", "floral", "smokey flavor"
- **Makeup**: "matte", "dewy", "long-lasting", "nude shades"
- **Complex queries**: "moisturizing with vitamin c", "vanilla fragrance"

### Understanding Results

- **Similarity Score**: How closely the product matches your search semantically
- **Relevance Score**: Overall relevance considering all factors
- **Match Type**:
  - 🧠 Semantic Match: Found through AI understanding
  - 🔤 Keyword Match: Contains the exact keywords
  - ✅ Exact Ingredient: Contains the exact ingredient
  - 🔍 Expanded Search: Found through concept expansion
- **Matched Ingredients**: Specific ingredients that matched your search

## API Configuration

The OpenAI API key is hardcoded in the application. To use your own key:
1. Replace the `API_KEY` variable in `app.py`
2. Or modify the `IntelligentIngredientSearch` class initialization

## Troubleshooting

- **"Database path not found"**: Run the setup cells in `search.ipynb` first
- **No results found**: Try using Smart Search mode or broader terms
- **Slow searches**: First searches may be slower due to cache warming

## Architecture

- **Frontend**: Streamlit web interface
- **Vector Search**: Milvus for similarity search
- **Embeddings**: OpenAI text-embedding-3-small model
- **Intelligence**: GPT-3.5-turbo for concept expansion and relevance verification