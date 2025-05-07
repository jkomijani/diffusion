# Created by Javad Komijani (2024)

"""This is the setup script for `diffusion_model`."""

from setuptools import setup, find_packages


def readme():
    """Reads and returns the contents of the README.md file."""
    with open('README.md', encoding='utf-8') as f:
        return f.read()


setup(
    name='diffusion_model',
    version='1.0.0',
    description='Diffusion models for lattice field theory',
    url='http://github.com/jkomijani/diffusion_model',
    author='Javad Komijani',
    author_email='jkomijani@gmail.com',
    license='MIT',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    zip_safe=False
)
