from setuptools import setup

setup(
    name='hycore',
    version='0.75',
    packages=['hycore'],
    url='',
    license='',
    author='Sam Thiele',
    author_email='sam.thiele01@gmail.com',
    description='',
    include_package_data=True,
    install_requires=['hylite', 'gfit'],  # gfit also arrives via hylite; declared because generator.py imports it
)
