from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from typing import Optional

class LLMManager:
    def __init__(self, 
                 provider: str = "ollama",
                 model_name: str = "llama-3.3-70b-versatile",
                 api_key: Optional[str] = None,
                 temperature: float = 0.7):
        """
        Initialize LLM Manager
        
        Args:
            provider: LLM provider ('ollama', 'groq', 'openai')
            model_name: Model name to use
            api_key: API key for cloud providers (groq, openai)
            temperature: Temperature for response generation
        """
        self.provider = provider
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the appropriate LLM based on provider"""
        try:
            if self.provider == "ollama":
                print(f"Loading Ollama model: {self.model_name}")
                self.model = ChatOllama(
                    model=self.model_name,
                    temperature=self.temperature
                )
            
            elif self.provider == "groq":
                if not self.api_key:
                    raise ValueError("Groq API key required")
                print(f"Loading Groq model: {self.model_name}")
                self.model = ChatGroq(
                    model=self.model_name,
                    api_key=self.api_key,
                    temperature=self.temperature
                )
            
            elif self.provider == "openai":
                if not self.api_key:
                    raise ValueError("OpenAI API key required")
                print(f"Loading OpenAI model: {self.model_name}")
                self.model = ChatOpenAI(
                    model=self.model_name,
                    api_key=self.api_key,
                    temperature=self.temperature
                )
            
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
            
            print(f"LLM loaded successfully: {self.provider}/{self.model_name}")
            
        except Exception as e:
            print(f"Error loading LLM: {e}")
            raise
    
    def invoke(self, messages):
        """Invoke the LLM with messages"""
        if not self.model:
            raise ValueError("Model not loaded")
        return self.model.invoke(messages)