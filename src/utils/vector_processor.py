from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, JSONLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os

from pathlib import Path

from pinecone import Pinecone, ServerlessSpec

from src.core.logging import logger

import torch


load_dotenv()


class EmbeddingsManager:

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2", model_kwargs={"device": device})
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # FUNCTION TO HANDLE METADATA
    @classmethod
    def metadata_func(cls, record: dict, metadata: dict) -> dict:
        metadata["title"] = record.get("title")
        metadata["url"] = record.get("url")
        metadata["source_website"] = record.get("source_website")
        return metadata

    # LOADS ENTIRE DIRECTORY AND RETURN DOCUMENTS
    @classmethod
    def _read_directory(cls, dir_path: str = "datasets"):
        try:
            path = Path(dir_path)

            if not path.exists():
                raise FileNotFoundError(f"Directory not found: {dir_path}")

            loader = DirectoryLoader(
                path=dir_path,
                glob="**/*.json",
                loader_cls=JSONLoader,
                loader_kwargs={
                    "jq_schema": ".[]",
                    "content_key": "content",
                    "metadata_func": cls.metadata_func,
                },
                show_progress=True,
            )

            documents = loader.load()
            logger.info(f"Loaded {len(documents)} from {dir_path}")

            return documents

        except FileNotFoundError as e:
            logger.error(str(e))

        except Exception as e:
            logger.error(f"Unexpected error occured: {str(e)}")


    @classmethod
    def _split_documents(cls, documents):
        try:
            chunks = cls.splitter.split_documents(documents)
            
            logger.info(f"Documents split into {len(chunks)} chunks.")
            return chunks
        
        except Exception as e:
            logger.exception("Error while splitting documents")



    @classmethod
    def generate_embeddings(cls):
        try:
            documents = cls._read_directory()
            chunks = cls._split_documents(documents=documents)
            
            index_name = os.getenv("INDEX_NAME")
            existing_indexes = [index_info["name"] for index_info in cls.pc.list_indexes()]
            
            if index_name not in existing_indexes:
                logger.info(f"Creating Pinecone index: {index_name}")
                cls.pc.create_index(
                    name=index_name,
                    dimension=768,
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
            else:
                logger.info(f"Using existing index: {index_name}")
            
            vectorstore = PineconeVectorStore.from_documents(
                embedding=cls.embeddings,
                documents=chunks,
                index_name=index_name, 
                namespace="blogdata"
            )
            
            logger.info("Embedding generation completed.")
            return vectorstore

        except Exception:
            logger.exception("Embedding generation failed")
