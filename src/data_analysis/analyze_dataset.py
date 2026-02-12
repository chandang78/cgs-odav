"""
BDD100K Dataset Analysis Script.

This script launches the interactive Streamlit dashboard.
The dashboard computes and caches statistics to avoid re-parsing annotations.
"""

import logging
import subprocess
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Launch the Streamlit dashboard."""
    try:
        # Get the path to the dashboard script
        current_dir = Path(__file__).parent
        dashboard_path = current_dir / "dashboard.py"

        if not dashboard_path.exists():
            logger.error(f"Dashboard script not found at {dashboard_path}")
            return

        print()
        logger.info("=" * 35)
        logger.info("Launching interactive dashboard...")
        logger.info("=" * 35)
        logger.info("Dashboard will be available at: http://localhost:8501")
        logger.info("Press Ctrl+C twice in the terminal to stop the dashboard")

        # Launch streamlit
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(dashboard_path),
                "--server.port=8501",
                "--server.address=0.0.0.0",
            ],
            check=True,
        )
    except KeyboardInterrupt:
        logger.info("Dashboard stopped by user")
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to launch dashboard: {e}")
    except Exception as e:
        logger.error(f"Error launching dashboard: {e}")


if __name__ == "__main__":
    main()
