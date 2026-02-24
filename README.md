# gym_flexer

Python script that runs the newest version of MediaPipe as of 2/2026. Script read your gym poses and make you feel bigger than ever.

# <u>About gym_flexer</u>

Before you get up and going there is a little bit of a set up on your side. You will need to create a few folders and download a few .JPG for the images as well as get MediaPipe and OpenCV. I also ran into the issue of MediaPipe not wanting to run on the directory that Python was directly downloaded to. And I had uninstalled and downloaded only the older version of Python and it still didn't work. So I had to use a Python environment to make MediaPipe and OpenCV finally work together. There are 3 different poses that this picks up on. One being the basic double bicep curl, second is the arnold pose where one bicep is curled and the other hand is pointing, finally the third is a tricep flex.

Here is what you need to do:

* Download Python version (3.9 - 3.12)
* Create a environment in your code-editor that runs on the old Python ver.
* In the environment add a folder called "pictures" to the root
* In the environment folder drop in the files you download from here
* Upload photos you want to use to "pictures" folder and rename them to work
* Name the three photos you choose "double_biceps", "arnold", "spongebob". 

# <u>Little More Information</u>

I have added a test file in the stuff so you can test to see if it is even picking up on stuff and that your camera works. The test file simply tracks your hands and puts green dots on them.

I created this project for fun. I saw someone do something similar on Instagram and have had the idea for a while. I have been wanting to further help myself in my Python coding skills and I thought this was a great start. I learned a little more on reading documentation, the documentation for MediaPipe was outdated and had alot of errors. Due to the issues I had with documentation I learned to pull from other sources and different ways to trouble shoot. I hope to continue developing on this as well as to make more fun projects like this in the future.


