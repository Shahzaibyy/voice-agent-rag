"""
Streamlit Frontend UI for Voice Agent RAG
A clean and simple UI to interact with all backend endpoints
"""
import streamlit as st
import requests
import base64
import io
import os
from typing import Optional
import time
import streamlit.components.v1 as components

# Page configuration
st.set_page_config(
    page_title="Voice Agent RAG",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if "query_history" not in st.session_state:
    st.session_state.query_history = []
if "api_status" not in st.session_state:
    st.session_state.api_status = None
if "recorded_audio" not in st.session_state:
    st.session_state.recorded_audio = None


def check_api_health() -> Optional[dict]:
    """Check if backend API is healthy"""
    try:
        response = requests.get(f"{API_BASE_URL}/health/", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except Exception as e:
        st.error(f"API connection error: {str(e)}")
        return None


def query_endpoint(query: str, audio_data: Optional[str] = None) -> Optional[dict]:
    """Call the query endpoint"""
    try:
        payload = {"query": query}
        if audio_data:
            payload["audio_data"] = audio_data
        
        with st.spinner("Processing your query..."):
            response = requests.post(
                f"{API_BASE_URL}/query/",
                json=payload,
                timeout=60
            )
            response.raise_for_status()
            return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Query failed: {str(e)}")
        return None


def scrape_endpoint(url: str, max_pages: int) -> Optional[dict]:
    """Call the scrape endpoint"""
    try:
        payload = {"url": url, "max_pages": max_pages}
        
        with st.spinner("Starting scraping task..."):
            response = requests.post(
                f"{API_BASE_URL}/scrape/",
                json=payload,
                timeout=10
            )
            response.raise_for_status()
            return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Scraping failed: {str(e)}")
        return None


def get_scrape_status() -> Optional[dict]:
    """Get scraping/indexing status"""
    try:
        response = requests.get(f"{API_BASE_URL}/scrape/status", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Status check failed: {str(e)}")
        return None


def audio_to_base64(audio_bytes: bytes) -> str:
    """Convert audio bytes to base64 string"""
    return base64.b64encode(audio_bytes).decode('utf-8')


# Main UI
def main():
    # Header
    st.markdown('<h1 class="main-header">🎤 Voice Agent RAG</h1>', unsafe_allow_html=True)
    
    # Sidebar - API Status
    with st.sidebar:
        st.header("🔧 System Status")
        
        if st.button("Check API Health", use_container_width=True):
            health = check_api_health()
            if health:
                st.session_state.api_status = health
                st.success("✅ API is healthy")
            else:
                st.error("❌ API is not responding")
        
        if st.session_state.api_status:
            st.subheader("Services")
            services = st.session_state.api_status.get("services", {})
            for service, status in services.items():
                status_icon = "✅" if status else "❌"
                st.write(f"{status_icon} {service.title()}")
            
            st.subheader("Version")
            st.write(st.session_state.api_status.get("version", "Unknown"))
        
        st.divider()
        
        # Scrape Status
        st.subheader("📊 Vector Store Status")
        if st.button("Check Index Status", use_container_width=True):
            status = get_scrape_status()
            if status:
                st.metric("Indexed Chunks", status.get("indexed_chunks", 0))
                st.write(f"Status: **{status.get('status', 'unknown')}**")
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat & Voice Query", "🌐 Web Scraping", "📚 API Documentation"])
    
    # Tab 1: Chat & Voice Query
    with tab1:
        st.header("Ask Questions (Text or Voice)")
        
        # Input method selection
        input_method = st.radio(
            "Choose input method:",
            ["Text Input", "Voice Recording", "Audio File Upload"],
            horizontal=True
        )
        
        query_text = ""
        audio_base64 = None
        
        if input_method == "Text Input":
            query_text = st.text_area(
                "Enter your question:",
                placeholder="e.g., What curriculum does Sunmarke School follow?",
                height=100
            )
        
        elif input_method == "Voice Recording":
            st.markdown("""
            <div style='background-color: #e8f4f8; padding: 1rem; border-radius: 0.5rem; margin-bottom: 1rem;'>
                <h4>🎤 Live Voice Recording</h4>
                <p>Use the audio recorder below to record your question. Your browser will ask for microphone permission.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Custom HTML5 audio recorder using iframe communication
            recorder_id = "audio_recorder_widget"
            
            # HTML/JavaScript audio recorder
            recorder_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        padding: 20px;
                        margin: 0;
                    }}
                    .recorder-container {{
                        text-align: center;
                        padding: 20px;
                    }}
                    button {{
                        background-color: #e74c3c;
                        color: white;
                        border: none;
                        padding: 15px 30px;
                        font-size: 16px;
                        border-radius: 50px;
                        cursor: pointer;
                        margin: 10px;
                        font-weight: bold;
                        transition: all 0.3s;
                    }}
                    button:hover {{
                        background-color: #c0392b;
                        transform: scale(1.05);
                    }}
                    button:disabled {{
                        background-color: #95a5a6;
                        cursor: not-allowed;
                    }}
                    #stop-btn {{
                        background-color: #95a5a6;
                    }}
                    #status {{
                        margin-top: 15px;
                        font-size: 14px;
                        color: #34495e;
                    }}
                    audio {{
                        margin-top: 20px;
                        width: 100%;
                    }}
                </style>
            </head>
            <body>
                <div class="recorder-container">
                    <button id="record-btn">🎤 Start Recording</button>
                    <button id="stop-btn" style="display:none;">⏹ Stop Recording</button>
                    <div id="status"></div>
                    <audio id="audio-playback" controls style="display:none;"></audio>
                </div>
                
                <script>
                let mediaRecorder;
                let audioChunks = [];
                let stream;
                const recordBtn = document.getElementById('record-btn');
                const stopBtn = document.getElementById('stop-btn');
                const statusDiv = document.getElementById('status');
                const audioPlayback = document.getElementById('audio-playback');
                
                recordBtn.addEventListener('click', async () => {{
                    try {{
                        stream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
                        const mimeTypes = ['audio/webm', 'audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4'];
                        let selectedMimeType = '';
                        
                        for (let mimeType of mimeTypes) {{
                            if (MediaRecorder.isTypeSupported(mimeType)) {{
                                selectedMimeType = mimeType;
                                break;
                            }}
                        }}
                        
                        if (!selectedMimeType) {{
                            selectedMimeType = 'audio/webm';
                        }}
                        
                        mediaRecorder = new MediaRecorder(stream, {{ mimeType: selectedMimeType }});
                        audioChunks = [];
                        
                        mediaRecorder.ondataavailable = (event) => {{
                            if (event.data.size > 0) {{
                                audioChunks.push(event.data);
                            }}
                        }};
                        
                        mediaRecorder.onstop = () => {{
                            const audioBlob = new Blob(audioChunks, {{ type: selectedMimeType }});
                            const reader = new FileReader();
                            
                            reader.onloadend = () => {{
                                const base64data = reader.result.split(',')[1];
                                const mimeType = selectedMimeType;
                                
                                // Store in sessionStorage and trigger download
                                sessionStorage.setItem('recorded_audio_b64', base64data);
                                sessionStorage.setItem('recorded_audio_mime', mimeType);
                                
                                // Create download link
                                const url = URL.createObjectURL(audioBlob);
                                const a = document.createElement('a');
                                a.href = url;
                                a.download = 'recording.webm';
                                document.body.appendChild(a);
                                a.click();
                                document.body.removeChild(a);
                                URL.revokeObjectURL(url);
                                
                                // Show playback
                                audioPlayback.src = URL.createObjectURL(audioBlob);
                                audioPlayback.style.display = 'block';
                                statusDiv.innerHTML = '<span style="color: green; font-weight: bold;">✅ Recording saved! Please upload the downloaded file below.</span>';
                            }};
                            
                            reader.readAsDataURL(audioBlob);
                            stream.getTracks().forEach(track => track.stop());
                        }};
                        
                        mediaRecorder.start();
                        recordBtn.style.display = 'none';
                        stopBtn.style.display = 'inline-block';
                        statusDiv.innerHTML = '<span style="color: red; font-weight: bold;">🔴 Recording... Click Stop when finished.</span>';
                    }} catch (error) {{
                        statusDiv.innerHTML = '<span style="color: red;">❌ Error: ' + error.message + '</span>';
                        console.error('Error:', error);
                    }}
                }});
                
                stopBtn.addEventListener('click', () => {{
                    if (mediaRecorder && mediaRecorder.state !== 'inactive') {{
                        mediaRecorder.stop();
                        recordBtn.style.display = 'inline-block';
                        stopBtn.style.display = 'none';
                        statusDiv.innerHTML = '<span style="color: blue;">⏳ Processing...</span>';
                    }}
                }});
                </script>
            </body>
            </html>
            """
            
            # Display recorder
            components.html(recorder_html, height=350, key=recorder_id)
            
            st.info("💡 **Tip:** After recording, a file will be automatically downloaded. Upload it below to use it in your query.")
            
            # File uploader for the recorded audio
            recorded_file = st.file_uploader(
                "Upload your recorded audio file",
                type=["webm", "ogg", "mp4", "wav"],
                key="recorded_audio_upload"
            )
            
            if recorded_file:
                audio_bytes = recorded_file.read()
                st.session_state.recorded_audio = audio_bytes
                st.success(f"✅ Audio file loaded: {recorded_file.name} ({len(audio_bytes)} bytes)")
                st.audio(audio_bytes, format=recorded_file.type)
                audio_base64 = audio_to_base64(audio_bytes)
            else:
                # Check session state
                if st.session_state.recorded_audio:
                    current_audio = st.session_state.recorded_audio
                    st.audio(current_audio, format="audio/webm")
                    audio_base64 = audio_to_base64(current_audio)
                    st.metric("File Size", f"{len(current_audio) / 1024:.1f} KB")
                    if st.button("🗑️ Clear Recording", use_container_width=True, type="secondary"):
                        st.session_state.recorded_audio = None
                        audio_base64 = None
                        st.rerun()
                else:
                    audio_base64 = None
        
        elif input_method == "Audio File Upload":
            audio_file = st.file_uploader(
                "Upload audio file (WAV, MP3, M4A, WebM, OGG)",
                type=["wav", "mp3", "m4a", "webm", "ogg", "flac"]
            )
            if audio_file:
                audio_bytes = audio_file.read()
                audio_base64 = audio_to_base64(audio_bytes)
                st.success(f"✅ Audio file loaded: {audio_file.name} ({len(audio_bytes)} bytes)")
                st.audio(audio_bytes, format=audio_file.type)
        
        # Query button
        col1, col2 = st.columns([1, 4])
        with col1:
            submit_query = st.button("🚀 Submit Query", type="primary", use_container_width=True)
        
        # Process query
        if submit_query:
            if not query_text.strip() and not audio_base64:
                st.error("⚠️ Please provide either text query or audio file")
            else:
                result = query_endpoint(query_text, audio_base64)
                
                if result:
                    # Display transcribed query if audio was used
                    if result.get("transcribed_query"):
                        st.markdown('<div class="info-box">', unsafe_allow_html=True)
                        st.write("**Transcribed Query:**")
                        st.write(result["transcribed_query"])
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Display response
                    responses = result.get("responses", [])
                    if responses:
                        response = responses[0]
                        if response.get("success"):
                            st.markdown('<div class="success-box">', unsafe_allow_html=True)
                            st.subheader("🤖 AI Response")
                            st.write(response.get("text", "No response text"))
                            
                            # Response metadata
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Response Time", f"{response.get('response_time', 0):.2f}s")
                            with col2:
                                st.metric("Retrieved Chunks", result.get("retrieved_chunks", 0))
                            with col3:
                                st.metric("Total Time", f"{result.get('total_time', 0):.2f}s")
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Add to history
                            st.session_state.query_history.append({
                                "query": result.get("query", query_text),
                                "response": response.get("text", ""),
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                            })
                        else:
                            st.markdown('<div class="error-box">', unsafe_allow_html=True)
                            st.error(f"❌ Query failed: {response.get('error', 'Unknown error')}")
                            st.markdown('</div>', unsafe_allow_html=True)
        
        # Query History
        if st.session_state.query_history:
            st.divider()
            st.subheader("📜 Query History")
            for i, item in enumerate(reversed(st.session_state.query_history[-5:]), 1):
                with st.expander(f"Query {i} - {item['timestamp']}"):
                    st.write("**Question:**", item["query"])
                    st.write("**Answer:**", item["response"])
    
    # Tab 2: Web Scraping
    with tab2:
        st.header("🌐 Web Scraping & Indexing")
        st.info("Scrape a website and index its content for RAG queries")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            scrape_url = st.text_input(
                "Website URL",
                placeholder="https://example.com",
                value=""
            )
        
        with col2:
            max_pages = st.number_input(
                "Max Pages",
                min_value=1,
                max_value=200,
                value=50,
                step=10
            )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            start_scrape = st.button("🚀 Start Scraping", type="primary", use_container_width=True)
        
        with col2:
            check_status = st.button("📊 Check Status", use_container_width=True)
        
        # Start scraping
        if start_scrape:
            if not scrape_url:
                st.error("⚠️ Please enter a valid URL")
            elif not scrape_url.startswith(("http://", "https://")):
                st.error("⚠️ URL must start with http:// or https://")
            else:
                result = scrape_endpoint(scrape_url, max_pages)
                if result:
                    st.markdown('<div class="success-box">', unsafe_allow_html=True)
                    st.success("✅ Scraping task started!")
                    st.write(result.get("message", ""))
                    st.info("⏳ This is running in the background. Use 'Check Status' to monitor progress.")
                    st.markdown('</div>', unsafe_allow_html=True)
        
        # Check status
        if check_status:
            status = get_scrape_status()
            if status:
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.subheader("📊 Current Status")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Indexed Chunks", status.get("indexed_chunks", 0))
                with col2:
                    status_text = status.get("status", "unknown")
                    status_color = "🟢" if status_text == "ready" else "🟡"
                    st.metric("Status", f"{status_color} {status_text.title()}")
                st.markdown('</div>', unsafe_allow_html=True)
    
    # Tab 3: API Documentation
    with tab3:
        st.header("📚 API Endpoints Documentation")
        
        st.subheader("1. Query Endpoint")
        st.code("""
POST /api/v1/query/

Request Body:
{
    "query": "Your question here",  # Optional if audio_data provided
    "audio_data": "base64_encoded_audio"  # Optional
}

Response:
{
    "query": "final query text",
    "transcribed_query": "if audio was used",
    "responses": [{
        "model": "deepseek",
        "text": "AI response",
        "response_time": 1.23,
        "success": true
    }],
    "retrieved_chunks": 5,
    "total_time": 1.45
}
        """, language="json")
        
        st.subheader("2. Scrape Endpoint")
        st.code("""
POST /api/v1/scrape/

Request Body:
{
    "url": "https://example.com",
    "max_pages": 50
}

Response:
{
    "success": true,
    "pages_scraped": 0,
    "chunks_created": 0,
    "message": "Scraping started..."
}
        """, language="json")
        
        st.subheader("3. Status Endpoint")
        st.code("""
GET /api/v1/scrape/status

Response:
{
    "indexed_chunks": 150,
    "status": "ready"
}
        """, language="json")
        
        st.subheader("4. Health Endpoint")
        st.code("""
GET /api/v1/health/

Response:
{
    "status": "healthy",
    "version": "1.0.0",
    "services": {
        "deepseek": true,
        "assemblyai": true,
        "chroma_cloud": true
    }
}
        """, language="json")
        
        st.info("💡 **API Base URL:** " + API_BASE_URL)
        st.info("📖 **Full API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)")


if __name__ == "__main__":
    main()
