from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_pinecone import PineconeVectorStore

from src.core.logging import logger

from dotenv import load_dotenv

load_dotenv()


class OllamaManager:
    def __init__(self):
        logger.info("Initializing OllamaManager")
        try:
            self.llm = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.7)
            logger.info("ChatOllama model loaded successfully")
            
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-mpnet-base-v2",
                model_kwargs={"device": "cuda"},
            )
            logger.info("HuggingFace embeddings initialized")
            
            self.vector_store = PineconeVectorStore.from_existing_index(
                index_name="systemhelper", namespace="blogdata", embedding=embeddings
            )
            logger.info("Vector store connected successfully")
            
            self._initialize_prompt_template()
            logger.info("OllamaManager initialization completed")
        except Exception as e:
            logger.error(f"Failed to initialize OllamaManager: {str(e)}")
            raise

    def _initialize_prompt_template(self):
        logger.info("Initializing prompt template")
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a precise and reliable AI assistant answering questions using retrieved context and its metadata.

            Rules:
            - Use ONLY the provided context and metadata to answer.
            - Treat metadata as authoritative (e.g. source, date, author, document type).
            - Prefer newer or higher-priority sources when metadata indicates relevance.
            - Do NOT use prior knowledge.
            - Be concise, factual, and neutral.
            - When relevant, reference sources using metadata identifiers (e.g. [doc_id], [source]).

            Context:
            {context}

            Metadata:
            {metadata}
            """,
                ),
                ("user", "{input}"),
            ]
        )
        logger.info("Prompt template initialized")
        
    def _expand_query(self, query:str):
        logger.info(f"Expanding query: {query}")
        try:
            expansion_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        """You are an expert query expander. Expand the user's query to include relevant keywords, synonyms, and related concepts to improve retrieval results. Focus on maintaining the original intent while broadening the scope for better matches.""",
                    ),
                    ("user", "Expand this query for better search results: {input}"),
                ]
            )
            chain = expansion_prompt | self.llm
            expanded_query = dict(chain.invoke(input={"input": query}))["content"]
            logger.info(f"Expanded query: {expanded_query}")
            return expanded_query
        except Exception as e:
            logger.error(f"Error during query expansion: {str(e)}")
            raise        

    def chat_with_ollama(self, query: str):
        logger.info(f"Processing query: {query}")
        try:
            logger.debug("Searching vector store for similar documents")
            
            query = self._expand_query(query)
            
            logger.info(f"Query expanded successfully, performing similarity search. : {query}")
            
            data = dict(self.vector_store.similarity_search(query=query, k=1)[0])

            context = data["page_content"]
            metadata = data["metadata"]
            logger.info(f"Found relevant context from source: {metadata.get('source_website', 'Unknown')}")
            logger.info(f"Context retrieved:\n{context}")
            logger.info(f"Metadata - Title: {metadata.get('title', 'Unknown')}, URL: {metadata.get('url', 'Unknown')}, Source: {metadata.get('source_website', 'Unknown')}")

            metadata_str = f"Source: {metadata["source_website"]}, Title: {metadata["title"]}, Url: {metadata["url"]}"

            logger.debug("Invoking chain with context and query")
            chain = self.prompt | self.llm 

            res = dict(chain.invoke(input=
                {"context": context, "metadata": metadata_str, "input": query}
            ))
            logger.info("Query processing completed successfully")

            return res
        except Exception as e:
            logger.error(f"Error during chat processing: {str(e)}")
            raise
