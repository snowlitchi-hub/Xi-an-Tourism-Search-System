"""启动Flask服务器（debug=False，避免watchdog重启导致进程丢失）"""
from app import app

if __name__ == '__main__':
    print("=" * 60)
    print("启动 Flask 服务器 (debug=False)")
    print("=" * 60)
    app.run(host='127.0.0.1', port=5000, debug=False)
