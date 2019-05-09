1. Running Rainbow with & without VLAE on Space Invaders.
VLAE is trained on all 56 games. 
Only the latent space is passed into Rainbow.
     1. The VLAE did not perform as well. 
This could be because the VLAE isn't capturing all the information in space invaders that well. 
This can be evidenced in the VLAE reconstructions below. 
In future experiments, I want to try training the VLAE longer and on only a few games to start.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/current.png)

With the VLAE it maxes out at 700 after 4M iterations.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/Reward%20-%20w_%20VLAE%20-%20SpaceInvaders.png)

Without the VLAE it maxes out at 2000 after 4M iterations.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/Reward%20-%20Without%20VLAE%20-%20SpaceInvaders.png)

2. Run Rainbow with & without VLAE on Atlantis.
VLAE trained on all 56 games.
I chose Atlantis as the VLAE seemed to model it better. 
Only passed in latent spaces.
With the VLAE the reward maxed out at 17k after 1M iterations.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/Reward%20-%20Atlantis%20-%20with%20VLAE.png)

Without the VLAE the game maxed out at 11k after 1M iterations.
It got this only once but seemed to average about 1500 towards the end. 
The VLAE seemed to help with sample efficiency. 
I would now like to try training the VLAE only on Atlantis games and see how it does.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/Reward%20-%20no%20VLAE%20-%20Atlantis.png)

3. Running Rainbow with VLAE on Atlantis.
VLAE only trained on Atlantis. 
The reconstructions of the VLAE can be seen below. 
It seems to capture the main background, but obscures the reward and never puts ships into the air.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/current%20(1).png)

The algorithm performs extremely well only the latent space is passed in.
It reaches 50k in reward before 1M iterations. 
Once again, it goes down to about 1500 for a while. 
At least on Atlantis, the concept works very well when the reconstructions are better.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/reward-atlantis-VLAE1.png)

4. Running Rainbow with latent space only and the latent space concatenation on Atlantis. 
VLAE was trained on 10 games (Space Invaders, Atlantis, Air Raid, Zaxxon, Time Pilot, Gravitar, Name this Game, Solaris, Seaquest, River Raid).
Now the latent spaces are 84 long instead of 40 (to not have to downsample as much for the concatenation experiment). 
The reconstructions of the VLAE are below. 
The seem to be better than when the VLAE was trained on 56 games, but there is a weird black glob in some of them.??
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/epoch183.png)

Latent Only - Did not work very well on Atlantis.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200.png)

Latent Concat - Not a significant improvement.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(1).png)

5. Repeat above experiment for space invaders, name this game and seaquest.

**Space Invaders**

Latent Only - did fairly well compared to the other games. But still not a significant improvement.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(2).png)

Latent Concat - It performed better in the beginning, but had high variance.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(3).png)

**Seaquest**

Latent Only - did awful
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(4).png)

Latent Concat - not a significant improvment.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(5).png)

**Name This Game**

Latent Only - did awful
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(6).png)

Latent Concat - not a significant improvement in the beginning and then did worse.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(7).png)

6. Running Rainbow with & without VLAE (both latent only and concatenation) on Chopper Command. 
VLAE trained on 10 games in Experiment 4 (notice that it was not trained on Chopper Command).

**Chopper Command**

Latent Only - Did fairly well for not having been trained on the game.
![](https://github.com/BYU-PCCL/vae-rl/blob/master/results/images/pasted%20image%200%20(8).png)

Latent Concat - Did fairly well for not having been trained on the game.

The latent space only did not work very well. 
I do not plan on using it in future experiments, unless we can get very good reconstructions from the VLAE. 
The latent concatenation did okay, but was not a significant improvement.
7. Implement the CoordConv (https://eng.uber.com/coordconv/) solution into Rainbow and see if it makes a difference.
Run on Chopper Command, Name this Game, Seaquest, Space Invaders, and Atlantis.
Chopper Command
Name this Game
Seaquest
Space Invaders
Atlantis
8. Implement the CoordConv solution into the VLAE & see if it makes a difference in outputs.
It seemed to have better representations of Space Invaders. 
It also seemed to catch rewards better and to vary reconstructions across games. 
It also did not have as many black screens. It still is not perfect. But I think it is better.
9. Run the concatenation experiment on Space Invaders again, but with the VLAE weights trained with CoordConv.
This experiment did incredible in the beginning, completely beating out the original implementation of Rainbow.
10. I've been running the VLAE on 4 black & white consecutive images stacked together & it has not been doing super well.
Ideas for why it isn't working:
     1. Try w/ coordinate convolutions
     2. Try with 3 channels - didn't work
     3. Make sure it still works with color images - really didn't work. Going back and comparing old code.
11. I played with the data preprocessing to see if I could make it better.
Our Preprocessing
CV2
CV2 seems to capture more details, but sometimes misses small items like bullets. It also struggles with the reward on Space Invaders.
12. I reran the VLAE on this new data processing to see if I could get it to work again.
It's definitely starting to work again, but it is falling into mode collapse. 
It includes mostly the environments of the games (no objects that would be moving around - like ships in atlantis, aliens in space invaders). 
It also tends to put the wrong objects in the wrong games. 
I am considering implementing conditioning on the class into the autoencoder.
13. Implementing conditioning on the class into the VLAE w/ CoordConvs
Ideas for implementation:
   1. Concatenate a one-hot encoding of the class onto the input image and the latent variable. This idea came from a blog post that experiments on mnist. I don't understand how to add it onto the input (one hot that is 96 long???)(How does this deal with reconstruction?)
   2.Create an alpha and beta matrix where each row/column is coordinated with the class. For each layer, subtract alpha and divide by beta.
I tried to implement #2, but accidently only transformed the mus that build the latent space... 
Also, I got how to do #2 wrong. Here is the actual paper https://arxiv.org/pdf/1610.07629.pdf
Conditioning on the mus did not make much of a difference.
14. Implemented conditional instance normalization into the VLAE. 
As it is in the generator, I had to generate random classes to model in generate_samples.
This seemed to help get rid of the mode collapse.
The results of using this VLAE on our Rainbow implementation can be found below.
It seems that the conditioning did not improve anything on the Rainbow side...
I noticed that I didn't do the same preprocessing on the images in Rainbow - so none of the experiments above did as well as they could have.
15. Create experiment where VLAE is trained on 4 sequential images. 
This should capture more of the movement. 
The following images are the 4 channels of a reconstruction. 
Across the channels the game states look fairly similar, but there are a few that change. 
Overall, the reconstructions look pretty good.
channel 1
channel 2
channel 3
channel 4
16. Is it even possible to find a representation that would help the RL algorithm? Freeze the layers one by one.
