import os
import io
import logging
from flask import Flask, request, jsonify, send_file
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import tempfile
from werkzeug.utils import secure_filename

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Configure upload settings
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}

# Global variable to hold the model
model = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def init_model():
    """Initialize the Chatterbox TTS model on startup"""
    global model
    try:
        logger.info("Loading Chatterbox TTS model...")
        # Use CPU by default, change to "cuda" if you have GPU
        model = ChatterboxTTS.from_pretrained(device="cpu")
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 100MB.'}), 413

@app.errorhandler(400)
def bad_request(e):
    return jsonify({'error': 'Bad request'}), 400

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'sample_rate': model.sr if model else None
    })

@app.route('/tts', methods=['POST'])
def generate_speech():
    """
    Generate speech from text using Chatterbox TTS

    Parameters:
    - text (required): Text to synthesize
    - audio_file (optional): Audio file for voice cloning
    - repetition_penalty (optional): Controls repetition (default: 1.2)
    - min_p (optional): Minimum probability threshold (default: 0.05)
    - top_p (optional): Nucleus sampling (default: 1.0)
    - exaggeration (optional): Controls expressiveness (default: 0.5)
    - cfg_weight (optional): Classifier-Free Guidance (default: 0.5)
    - temperature (optional): Controls randomness (default: 0.8)
    """
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500

        # Get text parameter
        text = request.form.get('text')
        if not text:
            return jsonify({'error': 'Text parameter is required'}), 400

        # Get optional generation parameters with defaults from your main.py
        repetition_penalty = float(request.form.get('repetition_penalty', 1.2))
        min_p = float(request.form.get('min_p', 0.05))
        top_p = float(request.form.get('top_p', 1.0))
        exaggeration = float(request.form.get('exaggeration', 0.5))
        cfg_weight = float(request.form.get('cfg_weight', 0.5))
        temperature = float(request.form.get('temperature', 0.8))

        # Handle audio file for voice cloning
        audio_prompt_path = None
        temp_audio_file = None

        if 'audio_file' in request.files:
            file = request.files['audio_file']
            if file.filename != '' and allowed_file(file.filename):
                # Save uploaded file temporarily
                temp_audio_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                file.save(temp_audio_file.name)
                audio_prompt_path = temp_audio_file.name
                logger.info(f"Using uploaded audio file for voice cloning: {file.filename}")

        logger.info(f"Generating speech for text: '{text[:50]}...' with audio_prompt: {audio_prompt_path is not None}")

        # Generate speech
        if audio_prompt_path:
            wav = model.generate(
                text,
                audio_prompt_path=audio_prompt_path,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature
            )
        else:
            wav = model.generate(
                text,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=temperature
            )

        # Clean up temporary file
        if temp_audio_file:
            os.unlink(temp_audio_file.name)

        # Save generated audio to a temporary file
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        ta.save(temp_output.name, wav, model.sr)

        logger.info(f"Speech generation successful. Duration: {wav.shape[-1] / model.sr:.2f}s")

        # Return the audio file
        return send_file(
            temp_output.name,
            as_attachment=True,
            download_name='generated_speech.wav',
            mimetype='audio/wav'
        )

    except ValueError as e:
        logger.error(f"Invalid parameter: {e}")
        return jsonify({'error': f'Invalid parameter: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error generating speech: {e}")
        return jsonify({'error': f'Failed to generate speech: {str(e)}'}), 500

@app.route('/tts/json', methods=['POST'])
def generate_speech_json():
    """
    Generate speech from JSON payload instead of form data

    JSON body:
    {
        "text": "Text to synthesize",
        "repetition_penalty": 1.2,
        "min_p": 0.05,
        "top_p": 1.0,
        "exaggeration": 0.5,
        "cfg_weight": 0.5,
        "temperature": 0.8
    }
    """
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500

        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON payload required'}), 400

        text = data.get('text')
        if not text:
            return jsonify({'error': 'Text parameter is required'}), 400

        # Get optional parameters with defaults
        repetition_penalty = float(data.get('repetition_penalty', 1.2))
        min_p = float(data.get('min_p', 0.05))
        top_p = float(data.get('top_p', 1.0))
        exaggeration = float(data.get('exaggeration', 0.5))
        cfg_weight = float(data.get('cfg_weight', 0.5))
        temperature = float(data.get('temperature', 0.8))

        logger.info(f"Generating speech for text: '{text[:50]}...'")

        # Generate speech (no audio prompt support in JSON endpoint for simplicity)
        wav = model.generate(
            text,
            repetition_penalty=repetition_penalty,
            min_p=min_p,
            top_p=top_p,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature
        )

        # Save to temporary file and return
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        ta.save(temp_output.name, wav, model.sr)

        logger.info(f"Speech generation successful. Duration: {wav.shape[-1] / model.sr:.2f}s")

        return send_file(
            temp_output.name,
            as_attachment=True,
            download_name='generated_speech.wav',
            mimetype='audio/wav'
        )

    except ValueError as e:
        logger.error(f"Invalid parameter: {e}")
        return jsonify({'error': f'Invalid parameter: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error generating speech: {e}")
        return jsonify({'error': f'Failed to generate speech: {str(e)}'}), 500

if __name__ == '__main__':
    init_model()
    app.run(debug=True, host='0.0.0.0', port=5000)