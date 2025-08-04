#!/usr/bin/env python3
"""
Camera Optimization Helper
Find the best camera settings for your hardware.
"""

import cv2
import time
import sys

def find_optimal_settings(camera_index=0):
    """Find optimal camera settings for lowest latency."""
    
    print(f"🔧 Finding optimal settings for camera {camera_index}")
    
    # Test different backends
    backends = [
        ("GSTREAMER", cv2.CAP_GSTREAMER),
        ("V4L2", cv2.CAP_V4L2),
        ("ANY", cv2.CAP_ANY)
    ]
    
    best_config = None
    best_latency = float('inf')
    
    for backend_name, backend in backends:
        print(f"\n📹 Testing {backend_name} backend...")
        
        try:
            cap = cv2.VideoCapture(camera_index, backend)
            if not cap.isOpened():
                print(f"❌ Cannot open camera with {backend_name}")
                continue
                
            # Test different resolutions
            resolutions = [
                (320, 240),
                (640, 480), 
                (800, 600),
                (1280, 720)
            ]
            
            for width, height in resolutions:
                print(f"  🔍 Testing {width}x{height}...")
                
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_FPS, 60)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                
                # Try MJPEG
                try:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
                except:
                    pass
                
                # Measure latency
                latencies = []
                for _ in range(20):  # Test 20 frames
                    start = time.time()
                    ret, frame = cap.read()
                    end = time.time()
                    
                    if ret:
                        latencies.append((end - start) * 1000)  # Convert to ms
                        
                if latencies:
                    avg_latency = sum(latencies) / len(latencies)
                    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)
                    
                    print(f"    ⏱️  {avg_latency:.2f}ms avg latency @ {actual_width}x{actual_height}, {actual_fps:.1f}FPS")
                    
                    if avg_latency < best_latency:
                        best_latency = avg_latency
                        best_config = {
                            'backend': backend,
                            'backend_name': backend_name,
                            'width': actual_width,
                            'height': actual_height,
                            'fps': actual_fps,
                            'latency_ms': avg_latency
                        }
                else:
                    print(f"    ❌ Failed to capture frames")
                    
            cap.release()
            
        except Exception as e:
            print(f"❌ Error testing {backend_name}: {e}")
    
    if best_config:
        print(f"\n🏆 OPTIMAL CONFIGURATION FOUND:")
        print(f"   Backend: {best_config['backend_name']}")
        print(f"   Resolution: {best_config['width']}x{best_config['height']}")
        print(f"   FPS: {best_config['fps']:.1f}")
        print(f"   Latency: {best_config['latency_ms']:.2f}ms")
        
        # Generate code snippet
        print(f"\n💻 CODE FOR GELLO DATA COLLECTION:")
        print("   # Replace camera initialization with:")
        print(f"   self.camera = cv2.VideoCapture({camera_index}, {best_config['backend_name']})")
        print("   if self.camera.isOpened():")
        print(f"       self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, {best_config['width']})")
        print(f"       self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, {best_config['height']})")
        print(f"       self.camera.set(cv2.CAP_PROP_FPS, {int(best_config['fps'])})")
        print("       self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)")
        print("       self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))")
        
    else:
        print("\n❌ No optimal configuration found")
        
    return best_config

def test_camera_properties(camera_index=0):
    """Test which camera properties are supported."""
    
    print(f"🔍 Testing camera {camera_index} properties...")
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
        
    properties = [
        ("FRAME_WIDTH", cv2.CAP_PROP_FRAME_WIDTH),
        ("FRAME_HEIGHT", cv2.CAP_PROP_FRAME_HEIGHT),
        ("FPS", cv2.CAP_PROP_FPS),
        ("BUFFERSIZE", cv2.CAP_PROP_BUFFERSIZE),
        ("AUTO_EXPOSURE", cv2.CAP_PROP_AUTO_EXPOSURE),
        ("EXPOSURE", cv2.CAP_PROP_EXPOSURE),
        ("AUTO_WB", cv2.CAP_PROP_AUTO_WB),
        ("FOURCC", cv2.CAP_PROP_FOURCC),
        ("BRIGHTNESS", cv2.CAP_PROP_BRIGHTNESS),
        ("CONTRAST", cv2.CAP_PROP_CONTRAST),
        ("SATURATION", cv2.CAP_PROP_SATURATION)
    ]
    
    print("\n📊 Current camera properties:")
    for name, prop in properties:
        try:
            value = cap.get(prop)
            print(f"   {name}: {value}")
        except:
            print(f"   {name}: Not supported")
            
    cap.release()

if __name__ == "__main__":
    camera_index = 0
    if len(sys.argv) > 1:
        camera_index = int(sys.argv[1])
        
    print("🎥 GELLO Camera Optimization Helper")
    print("=" * 40)
    
    # Test camera properties
    test_camera_properties(camera_index)
    
    # Find optimal settings
    optimal = find_optimal_settings(camera_index)
    
    if optimal and optimal['latency_ms'] > 50:  # If latency is > 50ms
        print(f"\n⚠️  HIGH LATENCY DETECTED ({optimal['latency_ms']:.1f}ms)")
        print("💡 ADDITIONAL OPTIMIZATION TIPS:")
        print("   1. Try a different USB port (USB 3.0 if available)")
        print("   2. Check if other applications are using the camera")
        print("   3. Try a different camera if available")
        print("   4. Consider using a different camera backend")
        print("   5. Reduce image processing in your main loop")
        print("   6. Use threading for camera capture if needed")
    elif optimal:
        print(f"\n✅ Good latency ({optimal['latency_ms']:.1f}ms) - should work well for GELLO!")
