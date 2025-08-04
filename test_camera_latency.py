#!/usr/bin/env python3
"""
Camera Latency Test Script
Test different camera backends and settings to measure latency.
"""

import cv2
import time
import numpy as np

def test_camera_latency(camera_index=0, duration=10):
    """Test camera latency with different backends and settings."""
    
    backends = [
        ("CAP_GSTREAMER", cv2.CAP_GSTREAMER),
        ("CAP_V4L2", cv2.CAP_V4L2),  
        ("CAP_ANY", cv2.CAP_ANY)
    ]
    
    print(f"🔍 Testing camera latency for camera index {camera_index}")
    print(f"⏰ Test duration: {duration} seconds each\n")
    
    results = {}
    
    for backend_name, backend in backends:
        print(f"📹 Testing {backend_name}...")
        
        try:
            cap = cv2.VideoCapture(camera_index, backend)
            
            if not cap.isOpened():
                print(f"❌ Failed to open camera with {backend_name}")
                continue
                
            # Configure camera for low latency
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 60)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Try to set MJPEG codec
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            except:
                pass
                
            # Get actual settings
            actual_fps = cap.get(cv2.CAP_PROP_FPS)
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            buffer_size = int(cap.get(cv2.CAP_PROP_BUFFERSIZE))
            
            print(f"  📺 Settings: {actual_width}x{actual_height} @ {actual_fps:.1f}FPS, buffer: {buffer_size}")
            
            # Warm up
            for _ in range(10):
                ret, _ = cap.read()
                if not ret:
                    break
                    
            # Measure latency
            frame_times = []
            capture_times = []
            start_time = time.time()
            frame_count = 0
            
            while time.time() - start_time < duration:
                loop_start = time.time()
                
                # Flush buffer and capture
                ret, frame = None, None
                for _ in range(min(3, max(1, buffer_size))):
                    capture_start = time.time()
                    ret, frame = cap.read()
                    capture_end = time.time()
                    if not ret:
                        break
                        
                loop_end = time.time()
                
                if ret:
                    frame_times.append(loop_end - loop_start)
                    capture_times.append(capture_end - capture_start)
                    frame_count += 1
                    
                    # Show live view every 10 frames
                    if frame_count % 10 == 0:
                        # Add timestamp overlay
                        timestamp = f"Frame: {frame_count}, Latency: {(loop_end - loop_start)*1000:.1f}ms"
                        cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.imshow(f'Camera Test - {backend_name}', frame)
                        
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q'):
                            break
                            
            cap.release()
            cv2.destroyAllWindows()
            
            if frame_times:
                avg_frame_time = np.mean(frame_times) * 1000  # Convert to ms
                avg_capture_time = np.mean(capture_times) * 1000
                actual_fps_measured = frame_count / duration
                
                results[backend_name] = {
                    'avg_frame_time_ms': avg_frame_time,
                    'avg_capture_time_ms': avg_capture_time,
                    'measured_fps': actual_fps_measured,
                    'frames_captured': frame_count
                }
                
                print(f"  ✅ Results:")
                print(f"     📊 Average frame time: {avg_frame_time:.2f}ms")
                print(f"     📊 Average capture time: {avg_capture_time:.2f}ms")
                print(f"     📊 Measured FPS: {actual_fps_measured:.1f}")
                print(f"     📊 Total frames: {frame_count}")
            else:
                print(f"  ❌ No frames captured")
                
        except Exception as e:
            print(f"  ❌ Error with {backend_name}: {e}")
            
        print()
    
    # Summary
    print("📋 SUMMARY:")
    print("=" * 50)
    if results:
        best_backend = min(results.keys(), key=lambda k: results[k]['avg_frame_time_ms'])
        print(f"🏆 Best backend: {best_backend}")
        print(f"   ⚡ Frame time: {results[best_backend]['avg_frame_time_ms']:.2f}ms")
        print(f"   📈 FPS: {results[best_backend]['measured_fps']:.1f}")
        
        print("\n📊 All Results:")
        for backend, data in results.items():
            print(f"   {backend}: {data['avg_frame_time_ms']:.2f}ms @ {data['measured_fps']:.1f}FPS")
    else:
        print("❌ No successful camera tests")
        
    return results

def test_camera_list():
    """Test which camera indices are available."""
    print("🔍 Scanning for available cameras...")
    available_cameras = []
    
    for i in range(10):  # Test indices 0-9
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                height, width = frame.shape[:2]
                available_cameras.append((i, width, height))
                print(f"✅ Camera {i}: {width}x{height}")
            cap.release()
        else:
            break
            
    if not available_cameras:
        print("❌ No cameras found")
    else:
        print(f"\n📹 Found {len(available_cameras)} camera(s)")
        
    return available_cameras

if __name__ == "__main__":
    print("🎥 GELLO Camera Latency Test")
    print("=" * 40)
    
    # First, find available cameras
    cameras = test_camera_list()
    
    if cameras:
        print(f"\n🎯 Testing camera latency...")
        # Test the first available camera
        camera_index = cameras[0][0]
        results = test_camera_latency(camera_index=camera_index, duration=5)
        
        print(f"\n💡 TIPS TO REDUCE LATENCY:")
        print("1. Use the fastest backend (usually GSTREAMER or V4L2)")
        print("2. Reduce resolution if possible")
        print("3. Increase FPS setting")
        print("4. Use buffer size = 1")
        print("5. Use MJPEG codec")
        print("6. Disable auto-exposure/white-balance")
        print("7. Use a faster USB port (USB 3.0+)")
        print("8. Close other applications using the camera")
        
    else:
        print("❌ No cameras available for testing")
