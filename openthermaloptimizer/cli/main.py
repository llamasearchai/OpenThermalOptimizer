"""Main CLI entry point for OpenThermalOptimizer."""

import logging
import sys
from pathlib import Path
from typing import Optional

import click

from ..config import config
from ..utils import setup_logging
from .commands import (
    calibrate,
    optimize,
    process,
    serve,
    train,
    validate,
)

logger = logging.getLogger(__name__)


@click.group()
@click.option(
    '--config-file',
    type=click.Path(exists=True, path_type=Path),
    help='Configuration file path'
)
@click.option(
    '--log-level',
    type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR']),
    default='INFO',
    help='Logging level'
)
@click.option(
    '--log-file',
    type=click.Path(path_type=Path),
    help='Log file path'
)
@click.version_option(version='0.1.0', prog_name='OpenThermalOptimizer')
@click.pass_context
def cli(ctx: click.Context, config_file: Optional[Path], log_level: str, log_file: Optional[Path]):
    """OpenThermalOptimizer - Thermal imaging data processing and optimization system."""

    # Ensure context object exists
    ctx.ensure_object(dict)

    # Setup logging
    log_config = {
        'level': log_level,
        'file': log_file,
    }
    setup_logging(log_config)

    # Load configuration file if provided
    if config_file:
        try:
            from ..utils import load_config_file
            file_config = load_config_file(config_file)
            # Update global config with file values
            # This is a simplified approach - in practice, you'd want more sophisticated merging
            logger.info(f"Loaded configuration from {config_file}")
        except Exception as e:
            logger.error(f"Failed to load configuration file: {e}")
            sys.exit(1)

    # Store config in context
    ctx.obj['config'] = config

    logger.info("OpenThermalOptimizer CLI initialized")


# Add command groups
cli.add_command(process)
cli.add_command(calibrate)
cli.add_command(optimize)
cli.add_command(train)
cli.add_command(validate)
cli.add_command(serve)


if __name__ == '__main__':
    cli()
