#!/usr/bin/env python3
"""
YouTube Video Clipper with Groq Whisper
Extracts key segments from YouTube videos based on transcription analysis
"""

import os
import re
import json
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple
import yt_dlp
from groq import Groq
from datetime import datetime, timedelta

class YouTubeClipper:
    def __init__(self, groq_api_key: str):
        """
        Initialize the YouTube Clipper
        
        Args:
            groq_api_key: Groq API key for Whisper
        """
        self.groq_client = Groq(api_key=groq_api_key)
        self.output_dir = Path("youtube_clips")
        self.output_dir.mkdir(exist_ok=True)
    
    def check_available_formats(self, url: str) -> None:
        """
        Check and display available formats for a YouTube video
        Useful for debugging download issues
        """
        print("Checking available formats...")
        ydl_opts = {'listformats': True, 'quiet': False}
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.extract_info(url, download=False)
        except Exception as e:
            print(f"Error checking formats: {e}")
    
    def download_youtube_video(self, url: str) -> Tuple[str, str]:
        """
        Download YouTube video and extract audio
        
        Args:
            url: YouTube video URL
            
        Returns:
            Tuple of (video_path, audio_path)
        """
        print(f"Downloading video from: {url}")
        
        # Configure yt-dlp options with flexible format selection
        ydl_opts = {
            'format': 'best[height<=720]/best[height<=1080]/best',  # Try 720p, then 1080p, then any best
            'outtmpl': str(self.output_dir / '%(title)s.%(ext)s'),
            'restrictfilenames': True,
            'writesubtitles': False,
            'writeautomaticsub': False,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Get video info
                info = ydl.extract_info(url, download=False)
                video_title = info['title']
                safe_title = re.sub(r'[^\w\s-]', '', video_title).strip()
                safe_title = re.sub(r'[-\s]+', '-', safe_title)
                
                print(f"Video title: {video_title}")
                
                # Download video
                ydl.download([url])
                
                # Find the downloaded video file - look for various extensions
                possible_extensions = ['*.mp4', '*.mkv', '*.webm', '*.avi', '*.mov']
                video_path = None
                
                for ext_pattern in possible_extensions:
                    video_files = list(self.output_dir.glob(ext_pattern))
                    if video_files:
                        # Find the most recently created file
                        video_path = str(max(video_files, key=os.path.getctime))
                        break
                
        except Exception as e:
            print(f"Error with first format, trying fallback formats...")
            # Try with more flexible format options
            ydl_opts_fallback = {
                'format': 'worst[ext=mp4]/worst',  # Try lowest quality as fallback
                'outtmpl': str(self.output_dir / '%(title)s.%(ext)s'),
                'restrictfilenames': True,
            }
            
            try:
                with yt_dlp.YoutubeDL(ydl_opts_fallback) as ydl:
                    info = ydl.extract_info(url, download=False)
                    ydl.download([url])
                    
                    # Find downloaded file
                    possible_extensions = ['*.mp4', '*.mkv', '*.webm', '*.avi', '*.mov']
                    video_path = None
                    
                    for ext_pattern in possible_extensions:
                        video_files = list(self.output_dir.glob(ext_pattern))
                        if video_files:
                            video_path = str(max(video_files, key=os.path.getctime))
                            break
                            
            except Exception as e2:
                raise Exception(f"Failed to download video with both methods: {str(e)} and {str(e2)}")
        
        if not video_path:
            raise Exception("Failed to find downloaded video file")
        
        print(f"Video saved: {video_path}")
        
        # Extract audio using FFmpeg with error handling
        audio_path = str(self.output_dir / f"{Path(video_path).stem}.wav")
        
        try:
            result = subprocess.run([
                'ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le',
                '-ar', '16000', '-ac', '1', '-y', audio_path
            ], check=True, capture_output=True, text=True)
            
            print(f"Audio extracted: {audio_path}")
            
        except subprocess.CalledProcessError as e:
            print(f"FFmpeg error: {e}")
            print(f"FFmpeg stdout: {e.stdout}")
            print(f"FFmpeg stderr: {e.stderr}")
            raise Exception(f"Failed to extract audio: {e}")
        
        return video_path, audio_path
    
    def transcribe_audio(self, audio_path: str) -> Dict:
        """
        Transcribe audio using Groq Whisper
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcription data with timestamps
        """
        print("Transcribing audio with Groq Whisper...")
        
        with open(audio_path, "rb") as file:
            transcription = self.groq_client.audio.transcriptions.create(
                file=file,
                model="whisper-large-v3",
                response_format="verbose_json",
                timestamp_granularities=["word", "segment"]
            )
        
        # Convert to dict if needed and ensure proper structure
        if hasattr(transcription, 'model_dump'):
            transcription_dict = transcription.model_dump()
        elif hasattr(transcription, 'dict'):
            transcription_dict = transcription.dict()
        else:
            transcription_dict = dict(transcription)
        
        print(f"Transcription complete. Found {len(transcription_dict.get('segments', []))} segments.")
        print(f"Full transcription keys: {transcription_dict.keys()}")
        
        # Debug: Print first segment structure
        if transcription_dict.get('segments'):
            first_segment = transcription_dict['segments'][0]
            print(f"First segment keys: {first_segment.keys()}")
            print(f"First segment: {first_segment}")
        
        return transcription_dict
    
    def identify_key_segments(self, transcription: Dict, method: str = "keyword") -> List[Dict]:
        """
        Identify important segments from transcription
        
        Args:
            transcription: Transcription data from Whisper
            method: Method to use ("keyword", "ai", or "length")
            
        Returns:
            List of key segments with timestamps
        """
        print(f"Identifying key segments using method: {method}")
        
        if method == "keyword":
            return self._identify_by_keywords(transcription)
        elif method == "ai":
            return self._identify_by_ai_groq(transcription)
        elif method == "length":
            return self._identify_by_length(transcription)
        else:
            # Fallback to keyword method
            return self._identify_by_keywords(transcription)
    
    def _identify_by_keywords(self, transcription: Dict) -> List[Dict]:
        """Identify segments containing important keywords"""
        important_keywords = [
            "important", "key", "main", "crucial", "essential", "highlight",
            "summary", "conclusion", "result", "discovery", "breakthrough",
            "lesson", "tip", "advice", "secret", "mistake", "problem", "solution",
            "first", "finally", "remember", "focus", "critical", "vital",
            "warning", "alert", "attention", "notice", "significant", "major"
        ]
        
        key_segments = []
        segments = transcription.get('segments', [])
        
        for segment in segments:
            # Handle both dict and object access
            if isinstance(segment, dict):
                start = segment.get('start', 0)
                end = segment.get('end', 0)
                text = segment.get('text', '')
            else:
                start = getattr(segment, 'start', 0)
                end = getattr(segment, 'end', 0)
                text = getattr(segment, 'text', '')
            
            text_lower = text.lower()
            matched_keywords = [k for k in important_keywords if k in text_lower]
            if matched_keywords:
                key_segments.append({
                    'start': start,
                    'end': end,
                    'text': text,
                    'score': len(matched_keywords),
                    'keywords': matched_keywords
                })
        
        # Sort by score and return top segments
        key_segments.sort(key=lambda x: x['score'], reverse=True)
        return key_segments[:5]  # Return top 5 segments
    
    def _identify_by_length(self, transcription: Dict) -> List[Dict]:
        """Select segments based on length and engagement indicators"""
        segments_with_score = []
        segments = transcription.get('segments', [])
        
        # Engagement indicators that suggest important content
        engagement_words = ["wow", "amazing", "incredible", "unbelievable", "shocking", 
                          "surprised", "interesting", "fascinating", "crazy", "insane"]
        
        for segment in segments:
            # Handle both dict and object access
            if isinstance(segment, dict):
                start = segment.get('start', 0)
                end = segment.get('end', 0)
                text = segment.get('text', '')
            else:
                start = getattr(segment, 'start', 0)
                end = getattr(segment, 'end', 0)
                text = getattr(segment, 'text', '')
            
            duration = end - start
            word_count = len(text.split())
            text_lower = text.lower()
            
            # Base score from duration and word density
            base_score = duration * (word_count / max(duration, 1))
            
            # Bonus for engagement words
            engagement_bonus = len([w for w in engagement_words if w in text_lower]) * 2
            
            # Bonus for questions (often important)
            question_bonus = text_lower.count('?') * 1.5
            
            total_score = base_score + engagement_bonus + question_bonus
            
            segments_with_score.append({
                'start': start,
                'end': end,
                'text': text,
                'score': total_score,
                'duration': duration,
                'word_count': word_count
            })
        
        # Sort by score and return top segments
        segments_with_score.sort(key=lambda x: x['score'], reverse=True)
        return segments_with_score[:5]
    
    def _identify_by_ai_groq(self, transcription: Dict) -> List[Dict]:
        """Use Groq AI models to identify the most important segments"""
        try:
            # Prepare segments data for analysis
            segments_data = []
            segments = transcription.get('segments', [])
            
            for i, segment in enumerate(segments[:30]):  # Limit to first 30 segments to avoid token limits
                # Handle both dict and object access
                if isinstance(segment, dict):
                    start = segment.get('start', 0)
                    end = segment.get('end', 0)
                    text = segment.get('text', '')
                else:
                    start = getattr(segment, 'start', 0)
                    end = getattr(segment, 'end', 0)
                    text = getattr(segment, 'text', '')
                
                segments_data.append({
                    "id": i,
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "text": text.strip()
                })
            
            prompt = f"""Analyze this video transcription and identify the 5 most important, interesting, or valuable segments for creating short clips.

Consider segments that contain:
- Key insights or important information
- Actionable advice or tips  
- Surprising or interesting facts
- Strong emotional moments
- Clear explanations of important concepts
- Memorable quotes or statements

Transcription segments:
{json.dumps(segments_data, indent=2)}

Return ONLY a JSON array with exactly 5 segments in this format:
[
  {{"start": 12.5, "end": 45.2, "text": "exact text from segment", "reason": "why this segment is valuable"}},
  {{"start": 67.1, "end": 89.3, "text": "exact text from segment", "reason": "why this segment is valuable"}}
]

Make sure the start/end times and text match exactly from the provided segments."""

            # Use Groq's Llama model for analysis
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "user", "content": prompt}
                ],
                model="llama-3.1-70b-versatile",  # Fast and capable model
                temperature=0.3,
                max_tokens=2000
            )
            
            response_text = chat_completion.choices[0].message.content.strip()
            
            # Try to extract JSON from the response
            try:
                # Look for JSON array in the response
                start_idx = response_text.find('[')
                end_idx = response_text.rfind(']') + 1
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx]
                    ai_segments = json.loads(json_str)
                    
                    # Validate and format the segments
                    validated_segments = []
                    for seg in ai_segments:
                        if all(key in seg for key in ['start', 'end', 'text']):
                            validated_segments.append({
                                'start': float(seg['start']),
                                'end': float(seg['end']),
                                'text': seg['text'],
                                'score': 5,  # High score for AI-selected segments
                                'reason': seg.get('reason', 'AI-identified as important')
                            })
                    
                    if validated_segments:
                        print(f"AI identified {len(validated_segments)} key segments")
                        return validated_segments[:5]
                        
            except json.JSONDecodeError as e:
                print(f"Failed to parse AI response as JSON: {e}")
                print(f"Response was: {response_text[:200]}...")
            
            # Fallback to keyword method if AI parsing fails
            print("AI analysis failed, falling back to keyword method")
            return self._identify_by_keywords(transcription)
            
        except Exception as e:
            print(f"AI analysis error: {e}, falling back to keyword method")
            return self._identify_by_keywords(transcription)
    
    def create_clips(self, video_path: str, segments: List[Dict], padding: int = 2) -> List[str]:
        """
        Create video clips from identified segments
        
        Args:
            video_path: Path to original video
            segments: List of segments with timestamps
            padding: Seconds to add before/after each segment
            
        Returns:
            List of created clip file paths
        """
        print(f"Creating {len(segments)} clips...")
        clip_paths = []
        
        for i, segment in enumerate(segments):
            start_time = max(0, segment['start'] - padding)
            end_time = segment['end'] + padding
            duration = end_time - start_time
            
            # Generate clip filename
            safe_text = re.sub(r'[^\w\s-]', '', segment['text'][:50]).strip()
            safe_text = re.sub(r'[-\s]+', '-', safe_text)
            clip_filename = f"clip_{i+1:02d}_{safe_text}.mp4"
            clip_path = str(self.output_dir / clip_filename)
            
            # Create clip using FFmpeg
            cmd = [
                'ffmpeg', '-i', video_path,
                '-ss', str(start_time),
                '-t', str(duration),
                '-c', 'copy',  # Copy without re-encoding for speed
                '-avoid_negative_ts', 'make_zero',
                '-y', clip_path
            ]
            
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                clip_paths.append(clip_path)
                print(f"Created clip {i+1}: {clip_filename}")
            except subprocess.CalledProcessError as e:
                print(f"Failed to create clip {i+1}: {e}")
        
        return clip_paths
    
    def process_youtube_video(self, url: str, method: str = "keyword", padding: int = 2) -> Dict:
        """
        Complete pipeline: download, transcribe, identify segments, and create clips
        
        Args:
            url: YouTube video URL
            method: Segment identification method
            padding: Padding seconds for clips
            
        Returns:
            Dictionary with results summary
        """
        try:
            # Download video and extract audio
            video_path, audio_path = self.download_youtube_video(url)
            
            # Transcribe audio
            transcription = self.transcribe_audio(audio_path)
            
            # Identify key segments
            key_segments = self.identify_key_segments(transcription, method)
            
            if not key_segments:
                print("No key segments identified!")
                return {"status": "error", "message": "No key segments found"}
            
            # Create clips
            clip_paths = self.create_clips(video_path, key_segments, padding)
            
            # Save transcription and segments info
            info_file = self.output_dir / "processing_info.json"
            with open(info_file, 'w') as f:
                json.dump({
                    "video_url": url,
                    "video_path": video_path,
                    "transcription_segments": len(transcription.segments),
                    "key_segments": key_segments,
                    "clips_created": clip_paths,
                    "processing_time": datetime.now().isoformat()
                }, f, indent=2)
            
            # Cleanup audio file
            os.remove(audio_path)
            
            return {
                "status": "success",
                "video_path": video_path,
                "clips_created": len(clip_paths),
                "clip_paths": clip_paths,
                "key_segments": key_segments
            }
            
        except Exception as e:
            return {"status": "error", "message": str(e)}


def main():
    """Example usage"""
    # Set your Groq API key
    GROQ_API_KEY = "your-api-key"  # Get from https://console.groq.com/
    
    # Initialize clipper (only Groq API key needed!)
    clipper = YouTubeClipper(GROQ_API_KEY)
    
    # Example YouTube URL - replace with your video
    youtube_url = "https://youtu.be/66jJj23QsMQ?si=j1YlD0l5Wk9QQMSa"
    
    # Optional: Check available formats first (uncomment to debug)
    # clipper.check_available_formats(youtube_url)
    # return
    
    # Process video - start with keyword method for reliability
    try:
        result = clipper.process_youtube_video(
            url=youtube_url,
            method="keyword",  # Start with keyword method - change to "ai" once working
            padding=3  # Seconds of padding before/after each segment
        )
        
        if result["status"] == "success":
            print(f"\n✅ Processing complete!")
            print(f"Created {result['clips_created']} clips:")
            for i, clip_path in enumerate(result['clip_paths'], 1):
                segment = result['key_segments'][i-1]
                print(f"  {i}. {Path(clip_path).name}")
                print(f"     Text: {segment['text'][:80]}...")
                if 'reason' in segment:
                    print(f"     AI Reason: {segment['reason']}")
                elif 'keywords' in segment:
                    print(f"     Keywords found: {', '.join(segment['keywords'])}")
                print()
                
            print(f"\n📁 All files saved to: {clipper.output_dir}")
        else:
            print(f"❌ Error: {result['message']}")
            
    except KeyboardInterrupt:
        print("\n🛑 Process interrupted by user")
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        print("\n🔧 Troubleshooting tips:")
        print("1. Check if FFmpeg is installed: ffmpeg -version")
        print("2. Verify your Groq API key")
        print("3. Try a different YouTube URL")
        print("4. Check your internet connection")


# Add a simple format checker script
def check_formats():
    """Standalone function to check video formats"""
    url = input("Enter YouTube URL to check formats: ")
    clipper = YouTubeClipper("dummy_key")  # No API key needed for format checking
    clipper.check_available_formats(url)


if __name__ == "__main__":
    main()
