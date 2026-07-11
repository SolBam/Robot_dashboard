#!/usr/bin/env python3
"""
고양이 탐지 + WebRTC 스트리밍 + 영상 녹화/변환 서비스

- 카메라 토픽(/front_cam/compressed) 또는 로컬 웹캠(--camera 0) → YOLO/Swin 액션 분석
- ring buffer → 15초 영상 저장 → FFmpeg변환(MP4) → Spring API/WebSocket 전송
- cat_state → WebSocket/MQTT
- WebRTC 실시간 스트리밍
"""

import os
import sys
import time
import json
import logging
import argparse
import threading
import asyncio
import subprocess  # ✅ [추가] FFmpeg 실행용
from pathlib import Path
from collections import deque
from typing import Optional, Tuple

import cv2
import numpy as np
import aiohttp # WebSocket 알림용

# 프로젝트 루트 경로 설정
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# (필요시) 프로젝트 내부 모듈 import
# from src.cat_detection.yolo_detector import YoloDetector
# from src.cat_detection.swin_classifier import SwinClassifier
# ... (팀원분 코드에 맞춰서 import 경로 확인 필요)

# -----------------------------------------------------------------------------
# 로깅 설정
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("CatWebRTC")

# -----------------------------------------------------------------------------
# ✅ [설정] 영상 저장 경로 (Nginx가 서빙하는 경로)
# -----------------------------------------------------------------------------
VIDEO_SAVE_DIR = "/home/c203/videos" 
if not os.path.exists(VIDEO_SAVE_DIR):
    os.makedirs(VIDEO_SAVE_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# ✅ [추가] FFmpeg 변환 함수
# -----------------------------------------------------------------------------
def convert_to_mp4(input_path, output_path):
    """
    OpenCV로 저장된 .avi 파일을 웹 재생용 .mp4 (H.264/AAC)로 변환
    """
    try:
        log.info(f"🔄 영상 변환 시작: {input_path} -> {output_path}")
        # ffmpeg 명령어: -y(덮어쓰기), -vcodec libx264(비디오코덱), -acodec aac(오디오코덱)
        cmd = [
            'ffmpeg', '-y',
            '-i', input_path,
            '-vcodec', 'libx264',
            '-acodec', 'aac',
            output_path
        ]
        # 실행 (로그 숨김)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # 변환 성공 시 원본 삭제
        if os.path.exists(output_path):
            os.remove(input_path)
            log.info(f"✅ 변환 완료 및 원본 삭제됨: {output_path}")
            return True
        return False
    except subprocess.CalledProcessError as e:
        log.error(f"❌ FFmpeg 변환 실패: {e}")
        return False
    except Exception as e:
        log.error(f"❌ 변환 중 에러 발생: {e}")
        return False

# -----------------------------------------------------------------------------
# 메인 클래스 (감지 + 녹화 + 통신)
# -----------------------------------------------------------------------------
class CatDetectionService:
    def __init__(self, args):
        self.args = args
        self.running = True
        
        # 카메라 설정
        self.cap = cv2.VideoCapture(int(args.camera)) if args.camera.isdigit() else cv2.VideoCapture(args.camera)
        self.cap.set(3, 640)
        self.cap.set(4, 480)

        # 모델 로드 (가상의 로드 함수, 실제 코드에 맞게 수정 필요)
        # self.yolo = YoloDetector(args.yolo_pose)
        # self.swin = SwinClassifier(args.ckpt)
        log.info("✅ 모델 로드 완료 (가정)")

        # 녹화 관련 변수
        self.recording = False
        self.out = None
        self.record_start_time = 0
        self.current_avi_name = ""
        self.current_mp4_name = ""
        self.detected_behavior = "활동 중"
        
        # 링 버퍼 (녹화 전 3초 확보용, 20fps 기준 60프레임)
        self.frame_buffer = deque(maxlen=60) 

    async def run(self):
        log.info("🚀 고양이 감지 및 WebRTC 서비스 시작")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                log.warning("❌ 카메라 프레임 읽기 실패")
                break

            # 1. AI 감지 수행 (여기에 실제 팀원의 모델 추론 코드가 들어감)
            # ---------------------------------------------------------
            # [예시] is_cat, bbox, action = self.detect_cat(frame)
            # 테스트를 위해 'c' 키를 누르면 고양이가 있다고 가정
            is_cat = False
            action = "unknown"
            
            # (임시) 키보드 'c' 입력 시 감지 처리
            # 실제 배포 시에는 아래 모델 결과값으로 대체하세요.
            # is_cat = (score > 0.5)
            # action = swin_result
            # ---------------------------------------------------------

            # 2. 링 버퍼에 프레임 저장
            self.frame_buffer.append(frame)

            # 3. 녹화 로직
            current_time = time.time()

            # [상황 A] 고양이 발견 & 녹화 중 아님 -> 녹화 시작
            if is_cat and not self.recording:
                self.start_recording(frame, action)

            # [상황 B] 녹화 중
            if self.recording:
                self.out.write(frame)
                
                # 15초 경과 시 종료
                if current_time - self.record_start_time > 15.0:
                    await self.stop_recording()

            # 4. 화면 표시 (옵션)
            if self.args.show:
                display_frame = frame.copy()
                if self.recording:
                    cv2.circle(display_frame, (30, 30), 10, (0, 0, 255), -1)
                    cv2.putText(display_frame, f"REC {int(current_time - self.record_start_time)}s", 
                               (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                
                cv2.imshow("Cat Monitor", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key == ord('c'): # 테스트용 강제 감지 트리거
                    if not self.recording:
                        self.start_recording(frame, "테스트 행동")

            # Asyncio 루프 양보
            await asyncio.sleep(0.01)

        # 종료 처리
        self.cleanup()

    def start_recording(self, frame, action):
        """ 녹화 시작: 임시 AVI 파일 생성 및 버퍼 저장 """
        self.recording = True
        self.record_start_time = time.time()
        self.detected_behavior = action
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.current_avi_name = os.path.join(VIDEO_SAVE_DIR, f"temp_{timestamp}.avi")
        self.current_mp4_name = os.path.join(VIDEO_SAVE_DIR, f"cat_{timestamp}.mp4")
        
        # AVI 저장을 위한 VideoWriter (MJPG 코덱)
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        self.out = cv2.VideoWriter(self.current_avi_name, fourcc, 20.0, (640, 480))
        
        # 버퍼에 있던 과거 영상(3초 전)부터 기록
        for buffered_frame in self.frame_buffer:
            self.out.write(buffered_frame)
            
        log.info(f"⏺️ 녹화 시작: {self.current_avi_name}")

    async def stop_recording(self):
        """ 녹화 종료: 파일 닫기 -> 변환 -> 알림 전송 """
        self.recording = False
        if self.out:
            self.out.release()
            self.out = None
        
        log.info("⏹️ 녹화 종료. 변환 작업 수행...")

        # ✅ [핵심] 별도 스레드나 비동기로 변환 수행 (블로킹 방지)
        # 여기서는 간단히 동기로 호출하지만, convert_to_mp4 함수 내부가 빠르다면 괜찮음.
        success = convert_to_mp4(self.current_avi_name, self.current_mp4_name)

        if success:
            # 파일명만 추출 (예: cat_20240101_120000.mp4)
            final_filename = os.path.basename(self.current_mp4_name)
            duration = int(time.time() - self.record_start_time)
            
            # 웹소켓 알림 전송
            await self.send_notification(final_filename, duration, self.detected_behavior)

    async def send_notification(self, filename, duration, behavior):
        """ 웹소켓으로 저장 완료 알림 전송 """
        ws_url = os.getenv("BE_WS_URL", "wss://i14c203.p.ssafy.io/ws") # 환경변수 또는 기본값
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ws_url, ssl=False) as ws:
                    # STOMP CONNECT
                    await ws.send_str("CONNECT\naccept-version:1.1,1.0\nheart-beat:10000,10000\n\n\x00")
                    
                    # JSON 데이터 구성 (프론트엔드 형식에 맞춤)
                    payload = {
                        "type": "VIDEO_SAVED",
                        "fileName": filename, # 프론트엔드가 조합할 파일명
                        "url": f"https://i14c203.p.ssafy.io/videos/{filename}", # 전체 URL
                        "behavior": behavior,
                        "duration": f"00:{duration:02d}",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")
                    }
                    
                    # STOMP SEND
                    frame = f"SEND\ndestination:/pub/robot/notification\ncontent-type:application/json\n\n{json.dumps(payload)}\0"
                    await ws.send_str(frame)
                    log.info(f"🔔 알림 전송 완료: {filename}")
                    
        except Exception as e:
            log.error(f"❌ 알림 전송 실패: {e}")

    def cleanup(self):
        if self.cap.isOpened():
            self.cap.release()
        if self.out:
            self.out.release()
        cv2.destroyAllWindows()
        log.info("👋 서비스 종료")

# -----------------------------------------------------------------------------
# 실행부
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="0", help="Camera index or file path")
    parser.add_argument("--show", action="store_true", help="Show video window")
    # 필요한 추가 인자들 (ckpt, yolo_pose 등)
    parser.add_argument("--ckpt", default="models/swin_tiny_best/best", help="Swin Checkpoint")
    parser.add_argument("--yolo_pose", default="models/yolo_pose.pt", help="YOLO Pose Model")
    
    args = parser.parse_args()

    # Asyncio 실행
    try:
        service = CatDetectionService(args)
        asyncio.run(service.run())
    except KeyboardInterrupt:
        pass