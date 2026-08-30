from setuptools import setup, find_packages

with open("README.md", "r") as fh:
    long_description = fh.read()

setup(
    name='hycore',
    version='0.76',
    packages=find_packages(exclude=['tests', 'tests.*']),
    url='https://github.com/samthiele/hycore',
    license='GPL-2.0',
    author='Sam Thiele',
    author_email='sam.thiele01@gmail.com',
    description='Data organisation and mosaics for hyperspectral drillcore',
    long_description=long_description,
    long_description_content_type='text/markdown',
    python_requires='>=3.8',
    include_package_data=True,
    install_requires=['hylite', 'gfit'],
    project_urls={
        'Documentation': 'https://samthiele.github.io/hycore/hycore.html',
        'Source': 'https://github.com/samthiele/hycore',
    },
)
