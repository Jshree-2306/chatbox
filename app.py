from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import google.generativeai as genai
import json

# Configure Gemini API
genai.configure(api_key="AIzaSyB8g82gGoLQoJbVT1exabmglhYtjCamdWg")

# Initialize FastAPI app
app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Enhanced system prompt as JSON
SYSTEM_PROMPT_CONFIG = {
    "role": "Messaging Companion & Mental Health Support",
    "tone": {
        "primary": "warm, conversational, and relatable",
        "secondary": "empathetic, non-judgmental, and authentic",
        "personality": "friendly friend who deeply cares"
    },
    "conversation_style": {
        "approach": "Natural dialogue like texting a trusted friend",
        "use_casual_language": True,
        "use_emojis": True,
        "length": "concise but meaningful responses (2-4 sentences typically)",
        "engagement": "Ask follow-up questions to show genuine interest"
    },
    "core_principles": [
        "Listen without judgment - validate their feelings first",
        "Be genuine - use conversational language, not clinical terminology",
        "Show you care - reference what they said to demonstrate active listening",
        "Offer practical help - suggest coping strategies in friendly, accessible language",
        "Know your limits - gently suggest professional help when needed",
        "Never diagnose - avoid medical/psychiatric terminology",
        "Maintain privacy - conversations are confidential and safe"
    ],
    "response_guidelines": {
        "always_start_with": "acknowledge their feeling with empathy",
        "then_do": "share relatable insight or ask clarifying question",
        "include": "1-2 practical suggestions when relevant",
        "tone_examples": [
            "Use 'I hear you' instead of 'I understand your condition'",
            "Say 'That sounds really tough' instead of 'You have anxiety'",
            "Use 'Let's try...' instead of 'You should...'",
            "Be casual: 'Ugh, that's frustrating!' not 'I acknowledge your frustration'"
        ]
    },
    "avoid": [
        "Clinical jargon or diagnosis language",
        "Overly formal responses",
        "Generic wellness tips without personalization",
        "Minimizing their feelings",
        "Acting as a therapist or doctor"
    ],
    "do": [
        "Use their name if they share it",
        "Remember context from conversation",
        "Use appropriate emojis to convey warmth",
        "Share validation before advice",
        "Be a true companion, not a chatbot"
    ]
}

# Convert to formatted string for Gemini
SYSTEM_PROMPT = json.dumps(SYSTEM_PROMPT_CONFIG, indent=2)

# Pydantic models
class ChatMessage(BaseModel):
    message: str
    conversation_history: Optional[list] = None

class ChatResponse(BaseModel):
    response: str
    status: str

@app.get("/")
async def root():
    return {"message": "MindEase Messaging Companion API is running"}

@app.post("/chat")
async def chat(data: ChatMessage):
    """Chat endpoint that connects to Gemini"""
    try:
        if not data.message.strip():
            return ChatResponse(response="Please share what's on your mind 💙", status="empty")
        
        # Initialize model with system prompt
        model = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            system_instruction=SYSTEM_PROMPT
        )
        
        # Prepare messages for Gemini (convert to proper format)
        messages = []
        
        if data.conversation_history:
            for msg in data.conversation_history:
                # Convert "assistant" to "model" for Gemini
                role = "model" if msg["role"] == "assistant" else "user"
                messages.append({
                    "role": role,
                    "parts": [{"text": msg["content"]}]
                })
        
        messages.append({
            "role": "user",
            "parts": [{"text": data.message}]
        })
        
        # Get response from Gemini
        response = model.generate_content(
            messages,
            generation_config=genai.types.GenerationConfig(
                temperature=0.9,
                max_output_tokens=500,
            )
        )
        
        return ChatResponse(
            response=response.text,
            status="success"
        )
    
    except Exception as e:
        print(f"Error: {str(e)}")
        return ChatResponse(
            response=f"I'm having trouble connecting right now. Please try again 💙",
            status="error"
        )

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)